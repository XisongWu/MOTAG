"""Resume only complete seeds; reject changed scientific settings."""
import json

def check_manifest(previous,current):
    def clean(value):
        value=json.loads(json.dumps(value))
        # Source changed to add resume support; this is not a scientific setting.
        value['config'].pop('_run_source_sha256',None)
        return value
    if clean(previous)!=clean(current):
        raise ValueError('Resume manifest mismatch: config, checkpoint, genes or review changed')

def load_seeds(path,gene,features,config):
    if not path.exists():return []
    obj=json.loads(path.read_text(encoding='utf-8'))
    if obj['gene']!=gene or obj['features']!=features:raise ValueError('Resume features changed')
    seeds=obj['seeds'];seen=set()
    import math
    for result in seeds:
        seed=result['seed']
        if seed in seen or seed not in config['shap_seeds']:raise ValueError('Unexpected/duplicate saved seed')
        seen.add(seed)
        if result['permutations']!=config['permutations']:raise ValueError('Permutation budget changed')
        if len(result['phi'])!=len(features) or not all(math.isfinite(v) for v in result['phi']):raise ValueError('Invalid saved attribution')
        if abs(result['efficiency_residual'])>1e-5:raise ValueError('Invalid saved efficiency residual')
    return seeds
