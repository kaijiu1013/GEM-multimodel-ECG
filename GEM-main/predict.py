import torch

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token
from transformers.generation.streamers import TextIteratorStreamer

from PIL import Image

import requests
from io import BytesIO

from pathlib import Path
import time
import subprocess
from threading import Thread

import os
os.environ["HUGGINGFACE_HUB_CACHE"] = os.getcwd() + "/weights"

# url for the weights mirror
REPLICATE_WEIGHTS_URL = "https://weights.replicate.delivery/default"
# files to download from the weights mirrors
weights = [
    {
        "dest": "liuhaotian/llava-v1.5-13b",
        # git commit hash from huggingface
        "src": "llava-v1.5-13b/006818fc465ebda4c003c0998674d9141d8d95f8",
        "files": [
            "config.json",
            "generation_config.json",
            "pytorch_model-00001-of-00003.bin",
            "pytorch_model-00002-of-00003.bin",
            "pytorch_model-00003-of-00003.bin",
            "pytorch_model.bin.index.json",
            "special_tokens_map.json",
            "tokenizer.model",
            "tokenizer_config.json",
        ]
    },
    {
        "dest": "openai/clip-vit-large-patch14-336",
        "src": "clip-vit-large-patch14-336/ce19dc912ca5cd21c8a653c79e251e808ccabcd1",
        "files": [
            "config.json",
            "preprocessor_config.json",
            "pytorch_model.bin"
        ],
    }
]

def download_json(url: str, dest: Path): 
    res = requests.get(url, allow_redirects=True)
    if res.status_code == 200 and res.content:
        with dest.open("wb") as f:
            f.write(res.content)
            print("json downloaded: ")
    else:
        print(f"Failed to download {url}. Status code: {res.status_code}")

def download_file(url: str, dest: Path):
    response = requests.get(url, stream=True)
    if response.status_code == 200:
        with dest.open("wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        print(f"Downloaded: {dest}")
    else:
        print(f"Failed to download {url}. Status code: {response.status_code}")

def download_weights(baseurl: str, basedest: str, files: list[str]):
    basedest = Path(basedest)
    start = time.time()
    print("downloading to: ", basedest)
    basedest.mkdir(parents=True, exist_ok=True)
    for f in files:
        dest = basedest / f
        url = os.path.join(REPLICATE_WEIGHTS_URL, baseurl, f)
        if not dest.exists():
            print("downloading url: ", url)
            if dest.suffix == ".json":
                download_json(url, dest)
            else:
                download_file(url, dest)
    print("downloading took: ", time.time() - start)

def load_image(image_file):
    if image_file.startswith('http') or image_file.startswith('https'):
        response = requests.get(image_file)
        image = Image.open(BytesIO(response.content)).convert('RGB')
    else:
        image = Image.open(image_file).convert('RGB')
        print("loaded image from local path: ", image_file)
    return image

# 设备自动检测
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Predictor class for inference
class Predictor:
    def setup(self) -> None:
        """Load the model into memory to make running multiple predictions efficient"""
        for weight in weights:
            download_weights(weight["src"], weight["dest"], weight["files"])
        disable_torch_init()
    
        self.tokenizer, self.model, self.image_processor, self.context_len = load_pretrained_model(
            "liuhaotian/llava-v1.5-13b", model_name="llava-v1.5-13b", model_base=None, load_8bit=False, load_4bit=False
        )
        print("model loaded at setup stage")

    def predict(
        self,
        image: str,  # 直接用字符串路径
        prompt: str,
        top_p: float = 1.0,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ):
        """Run a single prediction on the model"""
    
        conv_mode = "llava_v1"
        conv = conv_templates[conv_mode].copy() # 选择对话模板，将llava_v1的prompt对话模板取出, copy一份避免污染全局变量
        print("conv template loaded")

        image_data = load_image(str(image))
        image_tensor = self.image_processor.preprocess(image_data, return_tensors='pt')['pixel_values'].half().to(device) #将图片处理成模型需要的tensor格式
        print("image loaded and processed")
        # loop start
    
        # just one turn, always prepend image token
        inp = DEFAULT_IMAGE_TOKEN + '\n' + prompt # 在prompt前加上图片token，告诉模型这里有一张图片需要理解
        conv.append_message(conv.roles[0], inp) # 角色0是human，角色1是model ，将human的对话append到对话里    

        conv.append_message(conv.roles[1], None) # model的对话先占位，等生成了再填上
        prompt = conv.get_prompt() # 根据对话内容生成prompt
        print("prompt built")
    
        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(device) #将prompt转成token id的形式，unsqueeze(0)在最前面加一维batch维度
        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2 #取出对话分隔符 # stop_str是用来告诉模型生成到哪里结束的标志符，一般是"\n### "或者"\n\n### "，取决于sep_style
        keywords = [stop_str]
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, timeout=20.0) #用来流式输出生成的文本
        # stream=True时，模型生成文本会一边生成一边输出，不用等待全部生成完毕
        # skip_prompt=True表示streamer只输出生成的文本，不包含prompt部分
        # timeout表示如果20秒没有新文本生成就停止输出
        # 下面的thread是因为generate是阻塞的，所以放到单独线程里跑
        # 这样主线程就可以一边生成一边输出文本了
        # 另外，generate里有个参数叫stopping_criteria，可以用来控制生成到哪里结束
        # 但这个stopping_criteria只能传一个对象，不能传多个
        # 所以这里就用streamer来自己实现多关键字停止
        # 具体做法是每次从streamer里取出新生成的文本
        # 然后检查这个文本里有没有包含任何一个停止关键字
        # 如果有，就把这个关键字之后的文本都去掉，然后停止生成
        # 这样就实现了多关键字停止


        #     底层融合逻辑
        # self.model 实际是 LlavaLlamaForCausalLM，其 generate 方法会调用 prepare_inputs_labels_for_multimodal。
        # 在 prepare_inputs_labels_for_multimodal（llava_arch.py）中：
        # 首先用 vision encoder 处理图片，得到 image_features。
        # 遍历 input_ids，找到所有 image token 的位置。
        # 用 image_features 替换这些位置，将文本 embedding 和 image embedding 拼接成新的 inputs_embeds。
        # 最终，inputs_embeds 作为 LLM 的输入，完成多模态融合。
        print("input_ids shape:", input_ids.shape)
        print("image_tensor shape:", image_tensor.shape)
        print("prompt:", prompt)
        print("start generating")
        def run_generate():
            try:
                print("[DEBUG] Before self.model.generate")
                self.model.generate(
                    inputs=input_ids,
                    images=image_tensor,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    max_new_tokens=max_tokens,
                    streamer=streamer,
                    use_cache=True
                )
                print("[DEBUG] After self.model.generate (should not block)")
            except Exception as e:
                print("Exception in model.generate:", e)
                import traceback; traceback.print_exc()
                
        with torch.inference_mode():
            thread = Thread(target=run_generate)
            thread.start()
            print("[DEBUG] Before streamer for loop")
            prepend_space = False
            for new_text in streamer:
                print(f"[DEBUG] streamer yielded: {repr(new_text)}")
                if new_text == " ":
                    prepend_space = True
                    continue
                if new_text.endswith(stop_str):
                    new_text = new_text[:-len(stop_str)].strip()
                    prepend_space = False
                elif prepend_space:
                    new_text = " " + new_text
                    prepend_space = False
                if len(new_text):
                    yield new_text
            print("[DEBUG] streamer for loop ended")
            if prepend_space:
                yield " "
            thread.join()
    

# Example usage
predictor = Predictor()
predictor.setup()
for output in predictor.predict(
    image="c:\\Users\\Administrator\\Desktop\\8309961cc153f1c6658b2c1d1743c27c.png", 
    prompt="Describe this image."
):
    print(output)

