# ML4 · From the hinge loss to the dual problem

In [ML4](project_ML4.pdf), each hinge loss is the smallest nonnegative value of $`\xi_i`$ satisfying
$`1-y_i((K\alpha)_i+b)\leq\xi_i`$. We can therefore minimize

```math
\frac{\lambda}{2}\alpha^\top K\alpha+\frac{1}{n}\sum_{i=1}^n\xi_i
```

subject to these inequalities and $`\xi_i\geq0`$. Introduce a multiplier $`\mu_i\geq0`$ for each margin inequality and keep $`\xi_i\geq0`$ in the domain. With $`Y=\mathrm{diag}(y_1,\ldots,y_n)`$, the Lagrangian is

```math
\frac{\lambda}{2}\alpha^\top K\alpha
- (Y\mu)^\top K\alpha - b\,y^\top\mu
+ \sum_{i=1}^n \mu_i
+ \sum_{i=1}^n (1/n-\mu_i)\xi_i.
```

To obtain the dual objective, minimize over $`b,\xi,\alpha`$. The infimum over $`b`$ is finite only if $`y^\top\mu=0`$. The infimum over $`\xi\geq0`$ is finite only if $`\mu_i\leq1/n`$ for every $`i`$. This gives the feasible set $`M`$.

The two terms involving $`\alpha`$ can be written as

```math
\frac{\lambda}{2}(\alpha-Y\mu/\lambda)^\top K(\alpha-Y\mu/\lambda)
-\frac{1}{2\lambda}\mu^\top YKY\mu.
```

Since $`K`$ is positive semidefinite, $`\alpha=Y\mu/\lambda`$ minimizes this expression even when $`K`$ is singular. Substitution gives the dual objective $`D`$ in ML4. Its gradient is $`\nabla D(\mu)=\mathbf{1}-YKY\mu/\lambda`$.

## Projecting onto M

The function [`project(v, y)`](src/ml4/svm.py) minimizes $`\|\mu-v\|_2^2/2`$ over $`M`$. Introduce a multiplier $`t`$ for $`y^\top\mu=0`$. Minimizing over each interval $`[0,1/n]`$ gives

```math
\mu_i(t)=\min\bigl(1/n,\max(0,v_i-t y_i)\bigr).
```

The function $`t\mapsto y^\top\mu(t)`$ is continuous and nonincreasing. The code uses `brentq` to find a zero between $`-r`$ and $`r`$, where $`r=\max_i |v_i|+1/n`$. The resulting vector satisfies both the bounds and the equality.

## Computing the gap

For a feasible $`\mu`$, [`recover`](src/ml4/svm.py) takes $`\alpha=Y\mu/\lambda`$ and chooses $`b`$ to minimize $`f(\alpha,b)`$ for this $`\alpha`$.

As a function of $`b`$, the sum of hinge losses changes slope at the points $`t_i=y_i-(K\alpha)_i`$. Its initial slope is $`-p`$, where $`p`$ is the number of positive labels. Each point increases the slope by one, counting repeated values. If we sort the points in increasing order, every $`b`$ between the two entries at positions $`p`$ and $`p+1`$ minimizes the sum. The code takes their midpoint.

Now $`D(\mu)\leq\min f\leq f(\alpha,b)`$. The difference $`f(\alpha,b)-D(\mu)`$ is the stopping criterion in [`my_fit.py`](my_fit.py).
