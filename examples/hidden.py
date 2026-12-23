"""Round the fixed-velocity family for diagnostic scoring only.

The exact analytic family uses the unique positive radius solving the
potential equation. Floating-point samples do not inherit orbit theorems.
"""
from math import sqrt
from threebody import miracle1

def launch(n,ratio):
    eps=2.0**(-n)
    mu=eps**5
    z=ratio*sqrt(eps)
    x=.5*sqrt(1-eps**2)
    r=.5
    for _ in range(16):
        r=.125/(.25+2*mu/(1+mu)-mu/sqrt(r*r+z*z))
    y=-sqrt((r-x)*(r+x))
    return dict(masses=[.5,.5,mu],positions=[(x,y,0),(-x,-y,0),(0,0,z)],
                velocities=[(0,.5,0),(0,-.5,0),(0,0,2)])

if __name__=="__main__":
    for n,ratios in [(5,(.33,.35)), (8,(.345,.355)), (10,(.35,.355)),(12,(.35,.36))]:
        for ratio in ratios:
            print(n,ratio,format(miracle1(**launch(n,ratio)),'.13g'))

