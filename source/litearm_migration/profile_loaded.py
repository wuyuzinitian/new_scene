"""Opt-in profiling of the existing measured-grip compiler, without policy edits."""
import cProfile
import functools
import json
import pstats


def install():
    from isaaclab_pipeline import grasp_source_planning as source
    original = source.compile_actual_loaded_source
    if getattr(original, '_litearm_profiled', False):
        return

    @functools.wraps(original)
    def measured(task, *args, **kwargs):
        profile = cProfile.Profile()
        try:
            return profile.runcall(original, task, *args, **kwargs)
        finally:
            stats = pstats.Stats(profile)
            rows = [dict(file=file, line=line, function=name, calls=calls,
                         own_s=own, cumulative_s=cumulative)
                    for (file, line, name), (_, calls, own, cumulative, _) in stats.stats.items()]
            (task.cycle_dir/'actual_compiler_profile.json').write_text(json.dumps(dict(
                total_s=stats.total_tt, scope='Diagnostic profiler overhead included; nested timings overlap',
                functions=sorted(rows, key=lambda row: -row['cumulative_s'])), indent=2)+'\n')
    measured._litearm_profiled = True
    source.compile_actual_loaded_source = measured
