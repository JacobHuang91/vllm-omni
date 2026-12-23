# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen3-Omni-MoE pipeline topology (frozen).

Stage 0: Thinker — multimodal understanding + text generation
Stage 1: Talker  — text embeddings → RVQ codec codes
Stage 2: Code2Wav — RVQ codes → audio waveform
"""

import json
from dataclasses import replace
from pathlib import Path

from transformers import Qwen3OmniMoeConfig, Qwen3OmniMoeThinkerConfig
from vllm.logger import init_logger

from vllm_omni.config.endpoint_policy import EndpointRestriction, OmniServingCapability
from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
    pipeline_cfg_resolver,
)

_PROC = "vllm_omni.model_executor.stage_input_processors.qwen3_omni"
_CODEC = "vllm_omni.model_executor.models.qwen3_omni.codec_config"

logger = init_logger(__name__)

# [学习] 启动第 6.3 步找到的就是它. Qwen3-Omni 怎么分工: 三个阶段, 前一个的输出是后一个的输入
QWEN3_OMNI_PIPELINE = PipelineConfig(
    model_type="qwen3_omni_moe",
    default_session_mode="turn",
    duplex_plugin="vllm_omni.model_executor.models.qwen3_omni.duplex.plugin.Qwen3OmniDuplexPlugin",
    # [学习] 没有指定 --deploy-config 时, 用这份显卡设置
    default_deploy_config_name="qwen3_omni_moe.yaml",
    model_arch="Qwen3OmniMoeForConditionalGeneration",
    endpoint_restrictions=(
        EndpointRestriction(
            OmniServingCapability.COMPLETIONS,
            "Qwen3-Omni requires chat template structure for thinker-talker handoff. Use /v1/chat/completions instead.",
        ),
    ),
    stages=(
        # [学习] 阶段 0, Thinker: 听懂和看懂, 写出文字
        StagePipelineConfig(
            stage_id=0,
            model_stage="thinker",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            requires_multimodal_data=True,
            hf_config_name="thinker_config",
            engine_output_type="latent",
            custom_process_next_stage_input_func=(f"{_PROC}.thinker2talker_full_payload"),
            async_chunk_process_next_stage_input_func=(f"{_PROC}.thinker2talker_async_chunk"),
            # Duplex commits each utterance as a fresh request, so the turn-mode
            # native data plane also serves duplex. Resumable DFlash speech
            # acknowledges each segment before publishing to that plane.
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            supports_resumable_speech=True,
            sampling_constraints={"detokenize": True},
        ),
        # [学习] 阶段 1, Talker: 把文字变成声音编码. input_sources=(0,) 表示接在阶段 0 后面
        StagePipelineConfig(
            stage_id=1,
            model_stage="talker",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(0,),
            hf_config_name="talker_config",
            engine_output_type="latent",
            sync_process_input_func=f"{_PROC}.thinker2talker_token_only",
            custom_process_next_stage_input_func=(f"{_PROC}.talker2code2wav_full_payload"),
            async_chunk_process_next_stage_input_func=(f"{_PROC}.talker2code2wav_async_chunk"),
            first_frame_connector_spec_func=f"{_CODEC}.resolve_first_frame_connector_spec",
            first_frame_finalize_func=f"{_CODEC}.finalize_first_frame_decoder",
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            supports_resumable_speech=True,
            sampling_constraints={
                "detokenize": False,
                "stop_token_ids": [2150],
            },
            requires_full_payload_input=True,
            # A decode step feeds the code predictor's summed embedding plus the
            # thinker's text_step into PagedAttention, but only the layer-0
            # codec id enters the token stream. Replaying the prompt after a
            # preemption cannot rebuild layers 1..7 or last_talker_hidden, so
            # fail the request instead of resuming it from frame 0.
            recompute_preemption="fail",
        ),
        # [学习] 阶段 2, Code2Wav: 把声音编码变成能播放的声音
        StagePipelineConfig(
            stage_id=2,
            model_stage="code2wav",
            execution_type=StageExecutionType.LLM_GENERATION,
            input_sources=(1,),
            final_output=True,
            final_output_type="audio",
            hf_config_name="thinker_config",
            engine_output_type="audio",
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            supports_resumable_speech=True,
            sampling_constraints={"detokenize": True},
            requires_full_payload_input=True,
        ),
    ),
)

QWEN3_OMNI_RESUMABLE_PIPELINE = replace(
    QWEN3_OMNI_PIPELINE,
    model_type="qwen3_omni_moe_resumable",
    # Scheduler-owned chunk publication confirms the segment boundary before
    # forwarding Thinker's committed tokens and Talker's codec frames.
    stages=tuple(replace(stage, supports_native_mrv2_data_plane=False) for stage in QWEN3_OMNI_PIPELINE.stages),
)

# [学习] 另一套分工: 只有 Thinker, 只输出文字
QWEN3_OMNI_THINKER_ONLY_PIPELINE = PipelineConfig(
    model_type="qwen3_omni_moe_thinker_only",
    model_arch="Qwen3OmniMoeForConditionalGeneration",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="thinker",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            requires_multimodal_data=True,
            hf_config_name="thinker_config",
            engine_output_type="text",
            sampling_constraints={"detokenize": True},
        ),
    ),
)


# [学习] 启动第 6.3 步: 给 Qwen3-Omni 选一套分工. 默认是三个阶段
@pipeline_cfg_resolver(config_type=(Qwen3OmniMoeConfig, Qwen3OmniMoeThinkerConfig))
def resolve_qwen3_omni_pipeline(
    hf_config: Qwen3OmniMoeConfig | Qwen3OmniMoeThinkerConfig,
) -> PipelineConfig:
    """Select the right pipeline variant based on the HF config, since some variants,
    e.g., Qwen3-Omni-30B-A3B-Captioner, are thinker only.

    By default, we load the full pipeline, as this is the common case.
    """
    if isinstance(hf_config, Qwen3OmniMoeThinkerConfig):
        # Upstream get_config unwraps the checkpoint to the bare thinker config.
        # StageConfigFactory passes the rebuilt top-level config; for a direct
        # caller, read a local checkpoint directory and never refetch from the hub.
        enable_audio_output = _local_enable_audio_output(hf_config)
    else:
        enable_audio_output = getattr(hf_config, "enable_audio_output", True)
    # If we have a config and it explicitly disabled audio output, load thinker only
    # [学习] 模型不出声音 (如 Captioner): 只用 Thinker 一个阶段
    if not enable_audio_output:
        return QWEN3_OMNI_THINKER_ONLY_PIPELINE
    # [学习] 普通的 Qwen3-Omni 走这里: Thinker, Talker, Code2Wav 三个阶段
    return QWEN3_OMNI_PIPELINE


def _local_enable_audio_output(hf_config: Qwen3OmniMoeThinkerConfig) -> bool:
    """Read ``enable_audio_output`` from a local checkpoint's top-level config.

    Returns the documented full-pipeline default (True) when ``name_or_path``
    is not a local directory holding ``config.json`` or the file is unreadable.
    """
    name_or_path = getattr(hf_config, "name_or_path", None)
    if not name_or_path:
        return True
    config_path = Path(name_or_path) / "config.json"
    try:
        if not config_path.is_file():
            return True
        with config_path.open(encoding="utf-8") as config_file:
            return bool(json.load(config_file).get("enable_audio_output", True))
    except (OSError, ValueError, AttributeError) as e:
        logger.debug(f"Failed to read top-level config from {config_path}: {e}")
        return True
