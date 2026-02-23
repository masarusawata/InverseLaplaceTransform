from scipy.special import factorial, comb
import numpy as np


def CalcVi(n):
    """
    This function calculates Vi for Stehfest algorithm computation.
    n: The number used in the Stehfest algorithm.

    We don't need to use this function as long as computation time is short.
    It is recommended to use this function when we want to calculate a number of 
    numerical inverse laplace transform using the same n.
    """
    if n%2:
        raise Exception('n must be even number.')
    nhalf = n//2
    def Vi(i):
        kstart = (i+1)//2
        kend = min([i, nhalf])
        r = 0.0
        for k in range(kstart, kend + 1):
            r += k**(nhalf+1) * comb(2*k,k) / (factorial(nhalf-k) * factorial(i-k) * factorial(2*k-i))
        t = 1
        return r*(-2*((nhalf+i)%2)+1)
    
    return np.array([Vi(i) for i in range(1, n+1)])


def stehfest(f, t, n=18, Vi=None):
    """
    f: Function to be inverse laplace transformed
    t: Time
    n: The number used in the Stehfest algorithm.
    Vi: The set of values used in the Stehfest algorithm.

    Please refer to page 398 of the following book for detailed information.
    "Contributions in Petroleum Geology & Engineering 8 Well Test Analysis" by M.A.Sabet
    """
    if isinstance(Vi, np.ndarray):
        n = len(Vi)
    else:
        Vi = CalcVi(n)
    
    r = 0.0 * t
    ln2_t = np.log(2.0)/t
    for i in range(n):
        r += Vi[i] * f(ln2_t * (i+1))
    return r*ln2_t

def invF_stehfest(f, **kwargs):
    """
    This function returns the function that is inverse laplace transform of f.
    
    f: Function to be inverse laplace transformed
    n: The number used in the Stehfest algorithm.
    Vi: The set of values used in the Stehfest algorithm.
    """
    def g(t):
        return stehfest(f, t, **kwargs)
    return g