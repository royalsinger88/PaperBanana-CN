import asyncio
import os
import sys
from pathlib import Path

import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from agents.critic_agent import CriticAgent
from agents.planner_agent import PlannerAgent
from agents.polish_agent import PolishAgent
from agents.retriever_agent import RetrieverAgent
from agents.stylist_agent import StylistAgent
from agents.vanilla_agent import VanillaAgent
from agents.visualizer_agent import VisualizerAgent
from utils import config, generation_utils, paperviz_processor


def _load_fastapi_api_key_from_config():
    cfg_path = Path("/root/Gemini-FastAPI/config/config.yaml")
    if not cfg_path.exists():
        return ""
    try:
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        return (data.get("server") or {}).get("api_key") or ""
    except Exception:
        return ""


async def _run():
    api_key = os.getenv("GEMINI_FASTAPI_API_KEY") or _load_fastapi_api_key_from_config()
    base_url = os.getenv("GEMINI_FASTAPI_BASE_URL") or "http://127.0.0.1:8000"
    if not api_key:
        print("未检测到 GEMINI_FASTAPI_API_KEY，且未找到 /root/Gemini-FastAPI/config/config.yaml 中的 api_key。")
        return

    generation_utils.init_gemini_fastapi_provider(api_key=api_key, base_url=base_url)

    exp_config = config.ExpConfig(
        dataset_name="Demo",
        task_name="diagram",
        split_name="demo",
        exp_mode="dev_planner",
        retrieval_setting="none",
        model_name="gemini-3.1-pro",
        image_model_name="gemini-3.1-pro",
        provider="gemini_fastapi",
        work_dir=ROOT_DIR,
    )

    processor = paperviz_processor.PaperVizProcessor(
        exp_config=exp_config,
        vanilla_agent=VanillaAgent(exp_config=exp_config),
        planner_agent=PlannerAgent(exp_config=exp_config),
        visualizer_agent=VisualizerAgent(exp_config=exp_config),
        stylist_agent=StylistAgent(exp_config=exp_config),
        critic_agent=CriticAgent(exp_config=exp_config),
        retriever_agent=RetrieverAgent(exp_config=exp_config),
        polish_agent=PolishAgent(exp_config=exp_config),
    )

    data = {
        "filename": "demo_input",
        "caption": "A system diagram showing a three-stage pipeline with data ingestion, model training, and evaluation.",
        "content": "We propose a three-stage pipeline: (1) ingest data from multiple sources, "
                   "(2) train a transformer model with curriculum learning, and "
                   "(3) evaluate on downstream benchmarks.",
        "visual_intent": "Pipeline diagram with three blocks connected by arrows, use clean academic style.",
        "additional_info": {"rounded_ratio": "16:9"},
        "max_critic_rounds": 1,
        "candidate_id": 0,
    }

    result = await processor.process_single_query(data, do_eval=False)
    print("TEXT_OK", bool(result.get("target_diagram_desc0")))
    print("IMAGE_OK", bool(result.get("target_diagram_desc0_base64_jpg")))

    await generation_utils.close_gemini_fastapi_provider()


if __name__ == "__main__":
    asyncio.run(_run())
