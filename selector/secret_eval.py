
import sys, json
sys.path.insert(0, '.')
import kit
from joblib import Parallel, delayed
import importlib
import os
name = sys.argv[1]; tag = sys.argv[2]
mod = importlib.import_module(name)
secret = open('../secret.txt').read().split()
def one(k):
    kit.write('sec_' + tag, k, mod.select(k)); kit.write('sec_base', k, kit.baseline(k))
mod.select(secret[0])
Parallel(n_jobs=4)(delayed(one)(k) for k in secret)
new = kit.score('sec_' + tag, secret); base = kit.score('sec_base', secret)
print(kit.paired(new, base))
