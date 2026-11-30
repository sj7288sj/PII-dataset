"""Step 5 orchestrator running separated Step 5A (Oracle Gen) and Step 5B (Scoring)."""

from pathlib import Path

from dataset_pipeline.config import INTERMEDIATE_DATA_DIR, ORACLE_BACKEND
from dataset_pipeline.schemas import Step5AGenerationReport, Step5ScoringReport
from dataset_pipeline.step5a_oracle_gen import run_step5a_generation
from dataset_pipeline.step5b_oracle_score import run_step5b_scoring


def run_step5_pipeline(
    step4_path: Path = INTERMEDIATE_DATA_DIR / "step4_synthesized.jsonl",
    output_dir: Path = INTERMEDIATE_DATA_DIR,
    backend: str = ORACLE_BACKEND,
    resume: bool = True,
) -> tuple[Step5AGenerationReport, Step5ScoringReport]:
    """Run Step 5A response generation followed by Step 5B similarity scoring."""
    rep_a = run_step5a_generation(
        input_path=step4_path,
        output_dir=output_dir,
        backend=backend,
        resume=resume,
    )
    rep_b = run_step5b_scoring(
        step4_path=step4_path,
        step5a_path=output_dir / "step5a_oracle_raw.jsonl",
        output_dir=output_dir,
    )
    return rep_a, rep_b


if __name__ == "__main__":
    run_step5_pipeline()
