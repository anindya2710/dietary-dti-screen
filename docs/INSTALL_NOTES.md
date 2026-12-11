# Install notes

DeepPurpose 0.1.5 cannot be installed with `pip install DeepPurpose` and imported in a
current environment. This file explains each failure and what `requirements.txt`,
`pyproject.toml` and the `Makefile` do about it, so that a reader who hits one of them
can tell a packaging problem from a bug in this project.

The short version is `make setup`, which does the three steps in the required order. See
the [README](../README.md#install) for that path.

---

## The traps

Each of these will cost you an evening if you meet it cold.

**`pip install DeepPurpose` produces a package that cannot be imported.**
`DeepPurpose/utils.py` does `raise ImportError` at module level if `descriptastorus` is
missing. It is **not on PyPI** and **not in DeepPurpose's own `requirements.txt`**. It
must come from git — `requirements.txt` here handles it.

**`descriptastorus` needs `six` and does not say so.** `descriptastorus/raw.py` imports
`six` at module level, but the package declares only `pandas_flavor`, `rdkit`, `scipy`
and `numpy`. For years `six` arrived anyway, through `pandas → python-dateutil → six`.
`python-dateutil` dropped `six` after 2.9, so it no longer does, and the import now
fails in any fresh environment. DeepPurpose catches that `ModuleNotFoundError` and
re-raises it as "please install descriptastorus", which sends you after the wrong
package: it is installed, its own dependency is not. `requirements.txt` and
`pyproject.toml` both request `six` explicitly.

**`--no-deps` is deliberate.** DeepPurpose's declared requirements pull `ax-platform`
(→ botorch, gpytorch) and `dgllife`, neither of which this code path uses. Skipping them
takes the environment from ~244 packages to ~82.

**pandas gets downgraded, and it's unavoidable.** `DTI.py` imports
`lifelines.utils.concordance_index` at module level, and `lifelines` pins
`pandas<3.0`. On Colab, whose preinstalled pandas may be 3.x, pip downgrades it
mid-session and already-imported modules go stale — **restart the runtime** after install
(the notebook says so at the right moment).

**Checkpoints come from Harvard Dataverse.** `DTI.model_pretrained(model=...)` downloads
from `https://dataverse.harvard.edu/api/access/datafile/<id>`. Each model is loaded under
its own guard, so one failure degrades the ensemble rather than killing the run. If *all*
four fail, check that endpoint in a browser before debugging code.
