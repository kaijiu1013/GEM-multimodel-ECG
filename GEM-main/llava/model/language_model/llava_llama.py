#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

# llava_llama.py
# 作用：定义具体的多模态大语言模型类（如 LlavaLlamaForCausalLM），继承自 HuggingFace 的 LlamaForCausalLM，并集成了 llava_arch.py 的多模态处理能力。
# 主要内容：实现 forward、generate 等方法，调用 llava_arch.py 的多模态融合逻辑，实现完整的前向推理和生成。
# 位置：是“模型的具体实现”，对外暴露推理和训练接口。


from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn

from transformers import AutoConfig, AutoModelForCausalLM, \
                         LlamaConfig, LlamaModel, LlamaForCausalLM

from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.generation.utils import GenerateOutput

from ..llava_arch import LlavaMetaModel, LlavaMetaForCausalLM


class LlavaConfig(LlamaConfig):
    model_type = "llava_llama"


class LlavaLlamaModel(LlavaMetaModel, LlamaModel):
    config_class = LlavaConfig

    def __init__(self, config: LlamaConfig):
        super(LlavaLlamaModel, self).__init__(config)


class LlavaLlamaForCausalLM(LlamaForCausalLM, LlavaMetaForCausalLM):
    config_class = LlavaConfig

    def __init__(self, config):
        super(LlamaForCausalLM, self).__init__(config)
        self.model = LlavaLlamaModel(config)
        self.pretraining_tp = config.pretraining_tp
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_model(self):
        return self.model
    
    # forward 用于模型的基础推理和训练（计算 loss），只处理输入和输出，不做生成。
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        ecgs: Optional[torch.FloatTensor] = None,
        images: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[List[List[int]]] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]: 
        # 这是 Python 类型注解，表示这个函数的返回值可能是两种类型之一：
        # Tuple：一个元组（如 logits, loss 等）。
        # CausalLMOutputWithPast：transformers 库定义的标准输出对象，包含 logits、past_key_values 等信息。 这样写是为了兼容不同的返回格式，具体返回哪种类型取决于 return_dict 参数。

        if inputs_embeds is None:
            (
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                inputs_embeds,
                labels
            ) = self.prepare_inputs_labels_for_multimodal(
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                labels,
                ecgs,
                images,
                image_sizes
            )
            # 如果没有直接传入 embedding（inputs_embeds），就调用 prepare_inputs_labels_for_multimodal。
            # 这个函数会返回多个值（input_ids, position_ids, ...），用元组解包的方式一次性赋值给多个变量。
            # 这样可以同时更新所有输入参数，保证后续前向传播用的是融合后的 embedding 和 mask。

        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict
        )
    # 你的模型是多模态的，需要先把文本和图片等信息融合成 embedding（上面已经处理）。
    # 但实际的 transformer 网络推理和 loss 计算逻辑已经在父类（如 HuggingFace 的 LlamaForCausalLM）实现好了。
    # 所以你只需要把处理好的参数传给父类的 forward，复用它的底层实现，保证功能和兼容性。
    # 这样做可以避免重复造轮子，也方便后续维护和升级。

    # generate 用于实际文本生成任务，支持多模态输入，内部会调用 forward，但包含采样、解码等生成逻辑。
    @torch.no_grad()
    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        ecgs: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        image_sizes: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")

        if images is not None:
            (
                inputs,
                position_ids,
                attention_mask,
                _,
                inputs_embeds,
                _
            ) = self.prepare_inputs_labels_for_multimodal(
                inputs,
                position_ids,
                attention_mask,
                None,
                None,
                ecgs,
                images,
                image_sizes=image_sizes
            )

        else:
            inputs_embeds = self.get_model().embed_tokens(inputs)

        return super().generate(
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,

            **kwargs
        )

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None,
                                      inputs_embeds=None, **kwargs):
        ecgs = kwargs.pop("ecgs", None)
        images = kwargs.pop("images", None)
        image_sizes = kwargs.pop("image_sizes", None)
        inputs = super().prepare_inputs_for_generation(
            input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kwargs
        )
        if ecgs is not None:
            inputs['ecgs'] = ecgs
        if images is not None:
            inputs['images'] = images # inputs是字典类型
        if image_sizes is not None:
            inputs['image_sizes'] = image_sizes
        return inputs

AutoConfig.register("llava_llama", LlavaConfig)
AutoModelForCausalLM.register(LlavaConfig, LlavaLlamaForCausalLM)

# 这个文件定义了 LlavaLlamaForCausalLM 类，继承自 LlamaForCausalLM 和 LlavaMetaForCausalLM。
# 它重写了 forward 和 generate 方法，以支持多模态输入（文本+图像）。
# 具体融合逻辑在 prepare_inputs_labels_for_multimodal 方法中实现。
# 上层调用时，传入 input_ids（文本）和 images（图像），
# 底层会处理图像，提取特征，并将其与文本嵌入拼接后输入到 LLM 中，实现多模态融合。

# 详细讲解
# 遍历每个 batch 的 input_ids

# 检查有多少个 image token（IMAGE_TOKEN_INDEX）。
# 分割文本块

# 按 image token 的位置，把 input_ids 分割成若干文本块（即 <image> 前后的文本）。
# 文本 embedding

# 用 embedding 层将每个文本块转为 embedding。
# 拼接 embedding

# 按顺序拼接：文本 embedding + image embedding（由 vision encoder 得到）。
# 每遇到一个 image token，就插入对应的 image embedding。
# 合并为最终输入

# 用 torch.cat 合并所有 embedding，得到最终的 inputs_embeds，作为 LLM 的输入。
# 这样，模型在生成时就能同时利用文本和图像信息，实现多模态理解和生成。

# 总结
# 该方法会自动遍历文本和 image token，把 image embedding 插入到正确的位置，实现多模态融合。
# 这样，最终输入给 LLM 的 embedding 序列就是：
# [文本 embedding] + [image embedding] + [文本 embedding] + ...