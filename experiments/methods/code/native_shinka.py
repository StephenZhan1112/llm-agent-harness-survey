"""Native Shinka adaptive operator/model/island/novelty controller integration."""
import asyncio
import dataclasses
import os
from pathlib import Path
import random
import sys
from unittest.mock import patch

from .context import BudgetStop, EvaluationStop, MethodFailure, ProviderCallRefused, ProviderStop, write_json


def run(ctx):
    if len(set(ctx.models)) < 2:
        raise ValueError("Main Shinka profile requires genuinely distinct model arms")
    if "embedding" not in ctx.hooks or not ctx.cfg.get("embedding_model"):
        raise ValueError("Main Shinka requires a real, cost-accounted embedding hook")
    sys.path.insert(0, str(Path(ctx.cfg["native_source"])))
    import numpy as np
    import shinka.core.async_runner as ar
    import shinka.llm.llm as llm
    from shinka.llm.providers.result import QueryResult
    from shinka.core import EvolutionConfig, ShinkaEvolveRunner
    from shinka.database import DatabaseConfig, ProgramDatabase
    from shinka.launch import LocalJobConfig
    random.seed(ctx.random_seed)
    np.random.seed(ctx.random_seed)
    p = ctx.profile
    # Local aliases allow the native kwargs sampler to classify a transport. No
    # localhost HTTP is used: the lowest query seam is injected below, retaining
    # the native adaptive posterior, sampled model, operators, and QueryResult.
    aliases = {f"local/optimizer-{i}@http://127.0.0.1:1/v1": model
               for i, model in enumerate(ctx.models)}
    os.environ["LOCAL_OPENAI_API_KEY"] = "in-process-optimizer-transport"
    embedding_alias = "local/optimizer-embedding@http://127.0.0.1:1/v1"

    try:
        from shinka.llm.providers.errors import NonRetryableLLMError
    except ImportError:  # minimal doubles only; pinned class derives from ValueError
        NonRetryableLLMError = ValueError

    class BudgetDrainError(NonRetryableLLMError):
        """Budget denial seen by native code as an ordinary LLM failure: the
        pinned llm.py retry loop re-raises it unretried, and proposal, meta and
        per-job handlers catch Exception, so the job monitor keeps collecting."""

    class DeclinedCallDrainError(NonRetryableLLMError):
        """a call the provider still declined after the gateway's retries, seen
        by native code as a non-retryable LLM failure, so that patch step yields no
        program and the search resamples; nothing stops the run."""

    async def query_async(model_name, msg, system_msg, msg_history=None,
                          output_model=None, model_posteriors=None, **kwargs):
        if (ctx.output / "BUDGET_STOP.json").exists():
            # A real request already met the cap: admit no new controller model
            # work (proposal, novelty, meta). Embeddings are unchanged: proposal
            # novelty only; completed-job persistence reuses job.code_embedding.
            raise BudgetDrainError("No new native model work after a budget denial")
        messages = ([{"role": "system", "content": system_msg}] if system_msg else []) + \
                   list(msg_history or []) + [{"role": "user", "content": msg}]
        try:
            result = await asyncio.to_thread(ctx.model, messages, model=aliases[model_name],
                max_tokens=kwargs.get("max_tokens", p["max_tokens"]),
                temperature=kwargs.get("temperature"), tag="shinka_native_query")
        except BudgetStop as exc:
            # context.invoke/gate already wrote BUDGET_STOP.json. A BaseException
            # here would escape the native monitor's side-effect handlers.
            raise BudgetDrainError(str(exc)) from exc
        except ProviderCallRefused as exc:
            raise DeclinedCallDrainError(str(exc)) from exc
        usage = result.get("usage", {})
        return QueryResult(result["text"], msg, system_msg,
            [*list(msg_history or []), {"role": "user", "content": msg},
             {"role": "assistant", "content": result["text"]}], model_name, kwargs,
            input_tokens=usage.get("input_tokens", usage.get("inputTokens", 0)),
            output_tokens=usage.get("output_tokens", usage.get("outputTokens", 0)),
            cost=float(result.get("cost", 0.0)), model_posteriors=model_posteriors)

    class Embedding:
        def __init__(self, model_name):
            self.model_name = ctx.cfg["embedding_model"]

        async def embed_async(self, code):
            ctx.gate()
            single = isinstance(code, str)
            texts = [code] if single else code
            result = await asyncio.to_thread(ctx.invoke, "embedding", {
                "texts": texts, "model_id": self.model_name, "role": "embedding"})
            vectors = result["embeddings"]
            if len(vectors) != len(texts) or not all(vectors):
                raise MethodFailure("Real embedding provider returned empty/misaligned vectors")
            return (vectors[0] if single else vectors), float(result.get("cost", 0.0))

    os.environ["CODE_METHOD_CONFIG"] = str(ctx.config_path)
    evo = EvolutionConfig(task_sys_msg=ctx.cfg["candidate_interface"],
        num_generations=p["num_generations"], patch_types=p["patch_types"],
        patch_type_probs=p["patch_type_probs"], max_patch_resamples=p["max_patch_resamples"],
        max_patch_attempts=p["max_patch_attempts"], job_type="local", language="python",
        llm_models=list(aliases), llm_dynamic_selection=p["llm_dynamic_selection"],
        llm_dynamic_selection_kwargs={"cost_aware_coef": 0.5},
        llm_kwargs={"temperatures": [0.0, 0.5, 1.0], "max_tokens": p["max_tokens"]},
        meta_rec_interval=p["meta_rec_interval"], meta_llm_models=[next(iter(aliases))],
        meta_llm_kwargs={"max_tokens": p["max_tokens"]},
        embedding_model=embedding_alias, novelty_llm_models=[next(iter(aliases))],
        novelty_llm_kwargs={"max_tokens": p["max_tokens"]},
        max_novelty_attempts=p["max_novelty_attempts"],
        code_embed_sim_threshold=p["code_embed_sim_threshold"], use_text_feedback=True,
        init_program_path=str(ctx.seed), results_dir=str(ctx.output / "native"))
    db = DatabaseConfig(num_islands=p["num_islands"], archive_size=p["archive_size"],
                        migration_interval=10, migration_rate=0.1)
    job = LocalJobConfig(eval_program_path=str(Path(__file__).with_name("native_evaluator.py")),
        extra_cmd_args={"run_config": str(ctx.config_path)}, time="02:00:00",
        python_executable=ctx.cfg.get("python_executable", sys.executable))
    write_json(ctx.output / "native_config.json", {"evolution": dataclasses.asdict(evo),
        "database": dataclasses.asdict(db), "job": dataclasses.asdict(job), "model_aliases": aliases,
        "embedding_alias": {embedding_alias: ctx.cfg["embedding_model"]}})

    async def execute(runner):
        def in_flight():
            # Pinned _get_in_flight_work_count(): running jobs, active proposals,
            # failed DB retries and completed-job persistence (a held
            # processing_lock counts), i.e. work that finishes without proposals.
            count = getattr(runner, "_get_in_flight_work_count", None)
            return 0 if count is None else count()

        async def watch():
            draining = False
            while True:
                await asyncio.sleep(0.5)
                budget_stop = False
                try:
                    ctx.gate()
                except (ProviderStop, EvaluationStop):
                    runner.should_stop.set()
                    # Native _run_async waits on finalization_complete, not
                    # should_stop; mirror its internal terminal-stop handshake.
                    runner.finalization_complete.set()
                    return
                except BudgetStop:
                    budget_stop = True  # not fatal: drain admitted work below
                if not draining:
                    if not (budget_stop or (ctx.output / "BUDGET_STOP.json").exists()):
                        continue
                    # Budget exhaustion (a hook denial, or the gate at the floor)
                    # stops new proposal work only. Setting should_stop here would
                    # end the pinned job monitor's loop and abandon admitted
                    # evaluations; their own budget checks settle them instead.
                    draining = True
                    runner.cost_limit_reached = True  # pinned coordinator: no proposals
                    spent = float(getattr(runner, "total_api_cost", 0.0) or 0.0)
                    if spent > 0:
                        # Pinned monitor cost-limit drain: it keeps processing and
                        # sets both events itself once nothing runs or is proposed.
                        runner.evo_config.max_api_costs = spent
                # Zero native spend (cost is booked after job submission) has no
                # positive native threshold, and zero would divide by zero; and a
                # monitor gone after collecting cannot finalize. Either way, end
                # only once native in-flight work is zero, re-read after yielding
                # so a pending native hand-off runs first.
                if in_flight() == 0:
                    await asyncio.sleep(0.05)
                    if in_flight() == 0:
                        runner.should_stop.set()
                        runner.finalization_complete.set()
                        return
        watchdog = asyncio.create_task(watch())
        native = asyncio.create_task(runner.run_async())
        try:
            done, _ = await asyncio.wait(
                (native, watchdog), return_when=asyncio.FIRST_COMPLETED)
            if watchdog in done:
                # Observe unexpected gate errors instead of leaving native
                # finalization asleep. Normal watchdog completion still drains.
                await watchdog
            await native
        finally:
            for task in (native, watchdog):
                if not task.done():
                    task.cancel()
            await asyncio.gather(native, watchdog, return_exceptions=True)

    with patch.object(llm, "query_async", query_async), patch.object(ar, "AsyncEmbeddingClient", Embedding):
        runner = ShinkaEvolveRunner(evo_config=evo, db_config=db, job_config=job,
            max_evaluation_jobs=p["max_evaluation_jobs"], max_proposal_jobs=p["max_proposal_jobs"],
            max_db_workers=1, verbose=True)
        try:
            asyncio.run(execute(runner))
        except BudgetStop:
            pass
    if (ctx.output / "PROVIDER_STOP.json").exists():
        raise ProviderStop("Native Shinka stopped on provider refusal")
    if (ctx.output / "EVALUATION_STOP.json").exists():
        raise EvaluationStop("Native Shinka stopped after unscored evaluation")
    snapshot = ProgramDatabase(runner.db.config, read_only=True)
    try:
        programs = [program for program in snapshot.get_all_programs() if program.correct]
    finally:
        snapshot.close()
    programs.sort(key=lambda program: (-program.combined_score, program.generation,
                                      program.timestamp, program.id))
    seen, paths = set(), []
    for program in programs:
        if program.code in seen:
            continue  # Native islands can contain exact copies of one seed.
        seen.add(program.code)
        path = ctx.output / "nomination_candidates" / f"{len(paths):02d}_{program.id}.py"
        path.parent.mkdir(exist_ok=True)
        path.write_text(program.code)
        paths.append(path)
        if len(paths) >= p["nomination_shortlist"]:
            break
    if not paths:
        return ctx.seed, {"no_native_best": True}
    # Explicit study extension: native S search is unchanged, while the frozen
    # protocol nominates from its finite S-ranked shortlist using V only.
    chosen, nomination = ctx.nominate(paths)
    return chosen, {"native_best_id": runner.best_program_id,
                  "nomination": nomination,
                  "budget_stopped": (ctx.output / "BUDGET_STOP.json").exists()}
