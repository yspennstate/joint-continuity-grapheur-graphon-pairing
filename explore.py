#!/usr/bin/env python3
"""Independent finite checks for grapheur-graphon continuity. Exact arithmetic unless marked numeric.

Run: python3 explore.py
Writes checks.json. No random data and no network access.
"""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import comb, sqrt
from pathlib import Path
import json

COUNTS = defaultdict(int)
def check(condition, group):
    assert condition, group
    COUNTS[group] += 1

def canon(xs):
    ids = {}
    return tuple(ids.setdefault(x, len(ids)) for x in xs)

@lru_cache(None)
def partitions(n):
    if n == 0:
        return ((),)
    return tuple(p + (j,) for p in partitions(n-1)
                 for j in range((max(p)+2) if p else 1))

@dataclass(frozen=True)
class Model:
    name: str
    h: int
    # Unordered atomic edge with its TOTAL mass 2a_ij.
    edges: tuple
    b: tuple
    theta: F

    def types(self):
        out = []
        for i, j, w in self.edges:
            out += [(i,j,w/2), (j,i,w/2)]
        for i, w in enumerate(self.b):
            if w:
                out += [(i,None,w), (None,i,w)]
        if self.theta:
            out += [(None,None,self.theta)]
        assert sum(t[2] for t in out) == 1
        return tuple(out)

@lru_cache(None)
def endpoint_law(model, k):
    out = defaultdict(F)
    for choices in product(model.types(), repeat=k):
        endpoints, mass = [], F(1)
        for i, j, w in choices:
            for u in (i,j):
                endpoints.append(('fresh',len(endpoints)) if u is None else ('hub',u))
            mass *= w
        out[canon(endpoints)] += mass
    assert sum(out.values()) == 1
    return dict(out)

def graph_edges(p):
    return tuple(sorted({tuple(sorted((p[i],p[i+1]))) for i in range(0,len(p),2)}))

@lru_cache(None)
def density(p, weights, W):
    edges = graph_edges(p)
    assert all(i != j for i,j in edges)
    total = F(0)
    for c in product(range(len(weights)), repeat=max(p)+1):
        val = F(1)
        for x in c:
            val *= weights[x]
        for i,j in edges:
            val *= W[c[i]][c[j]]
        total += val
    return total

def direct_law(model, weights, W):
    """Enumerates hub colors and atomic Bernoullis; uses the defining Q formula."""
    degree = tuple(sum(weights[j]*W[i][j] for j in range(len(weights)))
                   for i in range(len(weights)))
    edge_density = sum(weights[i]*degree[i] for i in range(len(weights)))
    out = defaultdict(F)
    for c in product(range(len(weights)), repeat=model.h):
        color_mass = F(1)
        for x in c:
            color_mass *= weights[x]
        base = model.theta*edge_density + 2*sum(model.b[i]*degree[c[i]]
                                               for i in range(model.h))
        for bits in product((0,1), repeat=len(model.edges)):
            mass, value = color_mass, base
            for (i,j,w), bit in zip(model.edges,bits):
                probability = W[c[i]][c[j]]
                mass *= probability if bit else 1-probability
                value += w*bit
            if mass:
                out[value] += mass
    assert sum(out.values()) == 1
    return dict(out)

def tv(a,b):
    return sum(abs(a.get(x,F(0))-b.get(x,F(0))) for x in a.keys()|b.keys())/2

def falling(q,n):
    ans = 1
    for i in range(n):
        ans *= max(0,q-i)
    return ans

def colored_law(p_law,q):
    """Exact random-color channel, by partition coarsenings, not coordinates."""
    out = defaultdict(F)
    for p,mass in p_law.items():
        v = max(p)+1
        for merge in partitions(v):
            r = max(merge)+1
            out[tuple(merge[x] for x in p)] += mass*F(falling(q,r),q**v)
    return {p:w for p,w in out.items() if w}

def grid_law(model,q):
    """Enumerates the quotient directly from the measure formula."""
    out = defaultdict(F)
    for c in product(range(q),repeat=model.h):
        cells = [model.theta/F(q*q) for _ in range(q*q)]
        for i,j,w in model.edges:
            cells[c[i]*q+c[j]] += w/2
            cells[c[j]*q+c[i]] += w/2
        for i,w in enumerate(model.b):
            for j in range(q):
                cells[c[i]*q+j] += w/q
                cells[j*q+c[i]] += w/q
        assert sum(cells) == 1
        out[tuple(cells)] += F(1,q**model.h)
    return dict(out)

def grid_sample_law(model,q,k):
    out = defaultdict(F)
    for cells,mass in grid_law(model,q).items():
        for choices in product(range(q*q),repeat=k):
            val, endpoints = mass, []
            for x in choices:
                val *= cells[x]
                endpoints += [x//q,x%q]
            out[canon(endpoints)] += val
    return {p:w for p,w in out.items() if w}

def bit_law_for_partition(p,weights,W):
    """Graphon edge outcomes: one Bernoulli for each DISTINCT unordered edge."""
    edges = graph_edges(p)
    slots = [edges.index(tuple(sorted((p[i],p[i+1])))) for i in range(0,len(p),2)]
    out = defaultdict(F)
    for c in product(range(len(weights)),repeat=max(p)+1):
        mass = F(1)
        for x in c:
            mass *= weights[x]
        for bits in product((0,1),repeat=len(edges)):
            val = mass
            for (i,j),bit in zip(edges,bits):
                prob = W[c[i]][c[j]]
                val *= prob if bit else 1-prob
            out[tuple(bits[i] for i in slots)] += val
    return dict(out)

def cut_norm(weights,A,B):
    n = len(weights)
    return max(abs(sum(weights[i]*weights[j]*(A[i][j]-B[i][j])
                       for i in range(n) for j in range(n) if s[i] and t[j]))
               for s in product((0,1),repeat=n) for t in product((0,1),repeat=n))

def w1_discrete(a,b):
    points = sorted(a.keys()|b.keys())
    result, accum = F(0), F(0)
    for i,x in enumerate(points[:-1]):
        accum += a.get(x,F(0))-b.get(x,F(0))
        result += abs(accum)*(points[i+1]-x)
    return result

def empirical_mean_law(law,k):
    return {F(j,k):sum(m*comb(k,j)*x**j*(1-x)**(k-j) for x,m in law.items())
            for j in range(k+1)}

def main():
    models = (
        Model('dust',0,(),(),F(1)),
        Model('single_edge',2,((0,1,F(1)),),(F(0),F(0)),F(0)),
        Model('single_star',1,(),(F(1,2),),F(0)),
        Model('mixed_two_hubs',2,((0,1,F(1,4)),),(F(1,8),F(1,16)),F(3,8)),
        Model('mixed_triangle',3,((0,1,F(1,10)),(0,2,F(1,10)),(1,2,F(1,10))),
              (F(1,10),F(1,20),F(0)),F(2,5)),
    )
    weights = (F(1,3),F(2,3))
    graphons = (
        ('zero',((F(0),F(0)),(F(0),F(0)))),
        ('one',((F(1),F(1)),(F(1),F(1)))),
        ('half',((F(1,2),F(1,2)),(F(1,2),F(1,2)))),
        ('clique',((F(1),F(0)),(F(0),F(0)))),
        ('bipartite',((F(0),F(1)),(F(1),F(0)))),
        ('fractional',((F(1,5),F(3,4)),(F(3,4),F(2,7)))),
    )
    examples = []
    for model in models:
        for name,W in graphons:
            law = direct_law(model,weights,W)
            p = sum(weights[i]*weights[j]*W[i][j] for i in range(2) for j in range(2))
            s = sum(weights[i]*sum(weights[j]*W[i][j] for j in range(2))**2 for i in range(2))
            A = sum(w*w for i,j,w in model.edges)
            r = [2*model.b[i]+sum(w for u,v,w in model.edges if i in (u,v))
                 for i in range(model.h)]
            R = sum(x*x for x in r)
            check(A >= 0 and R-2*A >= 0 and 1-R+A >= 0,'second_moment_probability_coefficients')
            check(sum(x*x*mass for x,mass in law.items()) ==
                  A*p+(R-2*A)*s+(1-R+A)*p*p,'exact_second_moment')
            for k in range(1,5 if model.h <= 2 else 4):
                partition_law = endpoint_law(model,k)
                direct = sum(x**k*mass for x,mass in law.items())
                sampled = sum(mass*density(part,weights,W) for part,mass in partition_law.items())
                check(direct == sampled,'independent_moment_identity')
            if name == 'fractional':
                examples.append({'model':model.name,'moments':[str(sum(x**k*m for x,m in law.items())) for k in range(1,4)],
                                 'A':str(A),'R':str(R),'law_support_size':len(law)})
            # Full binary sampling identity, independent of power-moment comparison.
            k = 3
            sampled_bits = defaultdict(F)
            for part,mass in endpoint_law(model,k).items():
                for bits,v in bit_law_for_partition(part,weights,W).items():
                    sampled_bits[bits] += mass*v
            mixture = {bits:sum(m*x**sum(bits)*(1-x)**(k-sum(bits)) for x,m in law.items())
                       for bits in product((0,1),repeat=k)}
            check(tv(dict(sampled_bits),mixture) == 0,'conditional_iid_Bernoulli_identity')

        for k in (1,2,3):
            P = endpoint_law(model,k)
            for q in (1,2,3,7):
                C = colored_law(P,q)
                exact_collision = sum(m*(1-F(falling(q,max(p)+1),q**(max(p)+1))) for p,m in P.items())
                check(tv(P,C) <= exact_collision <= F(comb(2*k,2),q),'color_collision_bound')
                if k<=2 and q<=3:
                    check(C == grid_sample_law(model,q,k),'quotient_vs_partition_channel')

    # Exact total-variation product bound, including the factor 1/2.
    for den in (2,3,4):
        for i,j in product(range(den+1),repeat=2):
            a,b = (F(i,den),1-F(i,den)),(F(j,den),1-F(j,den))
            for k in (1,2,3,4):
                pa,pb = {},{}
                for bits in product((0,1),repeat=k):
                    va=vb=F(1)
                    for bit in bits:
                        va*=a[bit];vb*=b[bit]
                    pa[bits]=va;pb[bits]=vb
                check(tv(pa,pb) <= k*sum(abs(x-y) for x,y in zip(a,b))/2,'product_TV_constant')

    # Linear reconstruction: each column of I-T has l1 norm twice collision.
    for k in range(1,9):
        C = comb(2*k,2)
        q = 3*C
        for v in range(1,2*k+1):
            collision = 1-F(falling(q,v),q**v)
            check(2*collision <= F(2*C,q) < 1,'linear_channel_column_norm')
        check(F(k*q*q,2)/(1-F(2*C,q)) == F(27*k*C*C,2),
              'linear_constant_exact')
    pp = partitions(4)
    q = 3*comb(4,2)
    for p,r in combinations(pp,2):
        # Point masses also include looped partitions in the ambient channel.
        colored_tv = tv(colored_law({p:F(1)},q),colored_law({r:F(1)},q))
        check((1-F(2*comb(4,2),q)) <= colored_tv,'linear_channel_pair_test')

    # Every loop-free endpoint partition through three sampled edges.
    all_parts = [p for k in (1,2,3) for p in partitions(2*k)
                 if all(p[i]!=p[i+1] for i in range(0,2*k,2))]
    for (_,W),(_,V) in combinations(graphons,2):
        delta = cut_norm(weights,W,V)
        for p in all_parts:
            k = len(p)//2
            e = len(graph_edges(p))
            check(abs(density(p,weights,W)-density(p,weights,V)) <= e*delta,
                  'counting_lemma_constant_one')
            check(tv(bit_law_for_partition(p,weights,W),bit_law_for_partition(p,weights,V))
                  <= k*2**(k-1)*delta,'binary_law_counting_constant')
        for model in models:
            lw,lv = direct_law(model,weights,W),direct_law(model,weights,V)
            for k in (1,2,3):
                check(w1_discrete(lw,lv) <= 1/sqrt(k)+k*2**(k-1)*float(delta),
                      'Wasserstein_bound_graphon_only_numeric')

    for model in models:
        for _,W in graphons:
            law=direct_law(model,weights,W)
            for k in (1,2,3,7):
                check(w1_discrete(law,empirical_mean_law(law,k)) <= 1/(2*sqrt(k)),
                      'empirical_mean_half_constant_numeric')
    for model,other in combinations(models,2):
        for (_,W),(_,V) in combinations(graphons,2):
            lw,lv=direct_law(model,weights,W),direct_law(other,weights,V)
            delta=cut_norm(weights,W,V)
            for k in (1,2,3):
                eta=tv(endpoint_law(model,k),endpoint_law(other,k))
                check(abs(sum(x**k*m for x,m in lw.items())-sum(x**k*m for x,m in lv.items()))
                      <= eta+k*delta,'joint_moment_bound_with_exact_partition_TV')
                check(tv(empirical_mean_law(lw,k),empirical_mean_law(lv,k))
                      <= eta+k*2**(k-1)*delta,'joint_binary_bound_with_exact_partition_TV')
                check(w1_discrete(lw,lv) <= 1/sqrt(k)+float(eta+k*2**(k-1)*delta),
                      'joint_Wasserstein_bound_numeric')

    # Symmetrized finite stars and matchings: exact endpoint laws near boundary limits.
    for n in (1,2,3,5,10,30):
        star = Model('finite_star',n+1,tuple((0,j,F(1,n)) for j in range(1,n+1)),
                     (F(0),)*(n+1),F(0))
        matching = Model('matching',2*n,tuple((2*j,2*j+1,F(1,n)) for j in range(n)),
                         (F(0),)*(2*n),F(0))
        for k in (2,3):
            check(tv(endpoint_law(star,k),endpoint_law(models[2],k)) <= F(comb(k,2),n),
                  'finite_star_to_hub')
            check(tv(endpoint_law(matching,k),endpoint_law(models[0],k)) <= F(comb(k,2),n),
                  'matching_to_dust')

    # Numeric arithmetic in the rounded q choice, far below and at d=1.
    from math import ceil
    for d in (1.0,.5,.1,.01,1e-6,1e-12):
        q = ceil(d**(-1/3))
        for k in (1,2,3,10,100):
            lhs = k*q*q*d/2 + 2*comb(2*k,2)/q
            check(lhs <= 4*k*k*d**(1/3)*(1+1e-12),'rounded_holder_constant_numeric')

    # Fourier-Hadamard counterexample: matrix construction and exact cut norms.
    hadamard = []
    for m in (1,2,3):
        n = 2**m
        H = tuple(tuple(1 if (i&j).bit_count()%2 == 0 else -1 for j in range(n)) for i in range(n))
        check(all(sum(H[i][k]*H[j][k] for k in range(n)) == (n if i==j else 0)
                  for i in range(n) for j in range(n)),'Hadamard_orthogonality')
        # For fixed S, choose T as all positive or all negative column sums.
        maxsum = 0
        for S in product((0,1),repeat=n):
            cols = [sum(S[i]*H[i][j] for i in range(n)) for j in range(n)]
            maxsum = max(maxsum,sum(max(0,x) for x in cols),-sum(min(0,x) for x in cols))
        cn = F(maxsum,2*n*n)
        edge_density = F(sum(1+H[i][j] for i in range(n) for j in range(n)),2*n*n)
        check(edge_density == F(1,2)+F(1,2*n),'Hadamard_density')
        check(4*n*cn*cn <= 1,'Hadamard_cut_bound_squared_exact')
        hadamard.append({'n':n,'cut_norm_exact':str(cn),'edge_density':str(edge_density)})

    # Deliberately wrong identity: keeping parallel graphon factors gives p^k.
    p=F(1,2)
    check(p != p*p,'strongest_wrong_case_parallel_edges_detected')
    check(w1_discrete({F(0):1-p,F(1):p},{p:F(1)}) == F(1,2),
          'unrandomized_single_edge_failure')
    for n in (2,3,10,100):
        check(tv({F(1,2):F(1)},{F(1,2)+F(1,2*n):F(1)}) == 1,
              'total_variation_strengthening_failure')

    # Independent exact family: M_t=t M_edge+(1-t)lambda^2, d(M_t,M_s)=|t-s|/2.
    # Rectangle discrepancy upper bound: optimize overlap u at fixed st=z.
    for si,ti in product(range(11),repeat=2):
        s,t=F(si,10),F(ti,10)
        for ui in range(max(0,si+ti-10),min(si,ti)+1):
            u,z=F(ui,10),s*t
            probabilities={F(0):1-2*z+u*u,F(1,2):2*(z-u*u),F(1):u*u}
            discrepancy=sum(m*abs(x-z) for x,m in probabilities.items())
            formula=2*z*(1-2*z+u*u) if z<=F(1,2) else 2*u*u*(1-z)
            check(discrepancy == formula <= 2*z*(1-z) <= F(1,2),
                  'exact_rectangle_family_upper')
    for p in (F(0),F(1,7),F(1,2),F(1)):
        for t,s in product((F(0),F(1,3),F(1,2),F(1)),repeat=2):
            def family_law(t):
                out=defaultdict(F)
                out[(1-t)*p]+=1-p
                out[t+(1-t)*p]+=p
                return dict(out)
            check(w1_discrete(family_law(t),family_law(s)) == 2*p*(1-p)*abs(t-s),
                  'exact_family_Wasserstein')
            for k in (1,2,3,5):
                C=comb(2*k,2)
                moment_diff=abs(sum(x**k*m for x,m in family_law(t).items())-
                                sum(x**k*m for x,m in family_law(s).items()))
                check(moment_diff <= F(27*k*C*C,2)*abs(t-s)/2,
                      'linear_moment_bound_exact_metric_family')
    import sympy as sp
    tt,eps=sp.symbols('t eps')
    for k in range(2,11):
        moment=((1-tt)**k+(1+tt)**k)/sp.Integer(2)**(k+1)
        check(2*sp.diff(moment,tt).subs(tt,1) == sp.Rational(k,2),
              'grapheur_moment_lower_slope')
    for k in range(1,11):
        ratio=(1-(1-eps)**k)/eps
        check(sp.limit(ratio,eps,0) == k,'optimal_graphon_moment_constant')

    report = {'status':'PASS','arithmetic':'Fractions except named numeric groups',
              'checks':dict(sorted(COUNTS.items())),'total_checks':sum(COUNTS.values()),
              'fractional_graphon_examples':examples,'Hadamard_examples':hadamard,
              'limitations':'Finite sanity checks do not replace proofs; no general grapheur metric optimization is claimed.'}
    Path('checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__ == '__main__':
    main()
