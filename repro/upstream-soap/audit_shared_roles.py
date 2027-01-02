"""Audit the original dominator routine on explicit projection records.

This is a source-method probe, not a full SDFG capture or MATLAB run.
Run with a supplied DaCe source directory and SymPy/SciPy installed.
"""

import argparse
import ast
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace, MethodType

import sympy as sp

from open_solver import solve, numerical_check


def source_methods(root):
    """Compile the unmodified function bodies needed for the dominator probe."""
    path = root/"dace/transformation/estimator/soap"
    source = (path/"soap.py").read_bytes()
    utils = (path/"utils.py").read_bytes()
    tree = ast.parse(source)
    soap = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="SoapStatement")
    methods = [n for n in soap.body if isinstance(n,ast.FunctionDef)
               and n.name in ("calculate_dominator_size","simplify_dom_size")]
    helpers = [n for n in ast.parse(utils).body if isinstance(n,ast.FunctionDef)
               and n.name in ("d2sp","eq_accesses")]
    assert len(methods)==len(helpers)==2
    namespace = {"sp":sp}
    exec(compile(ast.Module(body=helpers+methods,type_ignores=[]),str(path/"soap.py"),"exec"),namespace)
    return namespace,sha256(source).hexdigest(),sha256(utils).hexdigest()


def probe(methods, *, same_output):
    """Supply explicit zero-offset base access records for the rank-k update."""
    dest = "A" if same_output else "C"
    params = lambda: SimpleNamespace(offsets={(0,0)},ssa_dim=[])
    phis = {"A":{"i*k":params(),"j*k":params()}}
    phis.setdefault(dest,{})["i*j"] = params()
    statement = SimpleNamespace(phis=phis,output_accesses={dest:SimpleNamespace(baseAccess="i*j")},
                                output_arrays={dest:("i*j",[])})
    for name in ("calculate_dominator_size","simplify_dom_size"):
        setattr(statement,name,MethodType(methods[name],statement))
    statement.calculate_dominator_size()
    work = sp.prod(statement.Dom_size.free_symbols)
    return statement.Dom_size,work


def main():
    """Reproduce the three-role objective and compare it with a union cap."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dace",type=Path)
    args = parser.parse_args()
    methods,soap_hash,utils_hash = source_methods(args.dace)
    print("soap.py sha256:",soap_hash)
    print("utils.py sha256:",utils_hash)
    print("SymPy:",sp.__version__)
    print("projection records are supplied explicitly; SDFG extraction is not run")
    for name,same_output in (("SYRK",False),("Cholesky update",True)):
        dom,work = probe(methods,same_output=same_output)
        i,j,k = sp.symbols("i j k")
        assert sp.expand(dom-(i*j+i*k+j*k))==0 and work==i*j*k
        request = f"{dom};{work}"
        response = solve(request)
        check = numerical_check(request,response)
        assert check["passed"]
        print(f"{name}: request={request}; rho={response.intensity}, X={response.budget}; numerical check passed")
    print("Both base accesses to A are charged separately even when their actual word images coincide.")


if __name__=="__main__":
    main()
