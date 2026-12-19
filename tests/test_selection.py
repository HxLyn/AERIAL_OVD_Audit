from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parents[1]/"scripts/reproduce_results.py"
s=spec_from_file_location("replay",p);m=module_from_spec(s);s.loader.exec_module(m)
def test_first_model_tie_rule():
    np.testing.assert_array_equal(m.pick(np.array([[1,1],[1,1+1e-11],[1,2]])),[0,0,1])
def test_inventory_design():
    assert m.INVENTORIES.shape==(15504,5)
    np.testing.assert_allclose(m.Q.sum(1),1)
    np.testing.assert_allclose(m.Q.sum(0),15504/20)
def test_conditional_interval():
    r=m.estimate(np.array([1.,0.,1.,2.]))
    assert r["point"]==1.
    np.testing.assert_allclose(r["ci95"],[.05,1.95])
