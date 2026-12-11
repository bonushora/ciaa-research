# Independent Numerical Reconstruction and Reproduction of a GPU-Observed FP16 Accumulation Discrepancy Using Exact CPU Arithmetic

**Thales Rangel** · [ORCID 0000-0002-0629-9731](https://orcid.org/0000-0002-0629-9731)

DOI: 10.5281/zenodo.25092592

## Abstract

We reconstruct the first 16 FP16 words of a GPU cumsum discrepancy from published decimals and numerically reproduce an observed value. Two enumeration procedures identify one word per position. The rational sum is `109/16384` (`0.00665283203125`), and simulated sequential FP16 accumulation yields `0.00732421875`, with a relative error of `10.091743119266055%`. The result matches the printed value at index 15 of an 8,388,608-input run. The study assesses arithmetic compatibility. Physical execution and the kernel mechanism remain open.

## Keywords

Floating point, FP16, cumulative sum, exact arithmetic, numerical reproduction, provenance.

## Introduction

Floating-point addition depends on evaluation order and accumulator format. A CPU/GPU discrepancy motivates comparison against explicit models. This study asks whether a uniquely reconstructed prefix can reproduce a value documented by Khandelwal at its reported precision. The analysis uses qualified M01 evidence and the M02 review.

## Related work

IEEE 754 defines formats and rounding. Higham analyzes different summation orders and methods. Kahan and Ogita, Rump and Oishi provide precedents for compensated summation and error-free transformations. Higham and Mary provide context for using different precisions. Steele and White study recoverable decimal conversion under a different printing rule. Neal illustrates exact summation with superaccumulators. MPFR and SoftFloat provide references for operations and rounding. ExBLAS and ReproBLAS address reproducible reductions. FPBench standardizes comparisons, FPTaylor and Gappa address bounds and proofs, and Herbie searches for rewrites. The M02 narrative review verified 18 prior-art sources and 20 references when including PyTorch context and Khandelwal’s artifact.

## Mathematical foundations

Let `xᵢ` denote exact inputs, `qᵢ` quantized inputs, `aᵢ` operands converted to the accumulator format, `z` the accumulator state and `y` the converted output. For finite values, the error decomposes into four terms.

```text
y − Σx = (Σq − Σx) + (Σa − Σq) + (z − Σa) + (y − z)
m = max(0, n − 1)
γₘ = mu / (1 − mu)
|z − Σa| ≤ γₘ Σ|aᵢ|
```

The sequential bound requires `mu < 1`, finite operands and each exact local sum to be zero or within the finite normal range, with `u` the accumulator’s unit roundoff. Final conversion is assessed separately, including the subnormal regime where applicable.

## Methods

M01 enumerated all 65,536 FP16 words, excluded 2,048 nonfinite patterns and compared the 63,488 finite words with the published decimals under `round(v, 6)`. One procedure used `struct` and the other rational decoding and exact rounding to millionths. Candidate sets agreed at all 16 positions. The summation experiments rounded to nearest with ties to even. The first converted input initialized accumulation. Each later addition rounded in the accumulator format, and each prefix output was converted without feedback. M01 checked all 16 prefixes of both models through independent `struct` conversions and verified each binary64 intermediate sum was exact before rounding. Documentary provenance was established by comparing the earlier captures byte for byte with both commit-pinned files.

## Experimental environment

The M01 laboratory recorded CPython 3.10.12, Linux 6.8.0-65-generic x86_64 and an AMD Ryzen 5 5600GT. Two hash seeds yielded byte-identical JSON in the recorded environment. The external record reports PyTorch 2.8.0+cu129 and NVIDIA L40S. M03 verified the artifacts by inspection and documentary comparison.

## Results

The laboratory recorded 38 passing tests, 13 synthetic cases, 52 model runs and 222 prefix-sum records, including empty prefixes, across four formats: FP16, BF16, FP32 and FP64. The external case was analyzed separately. Each of its 16 positions had one FP16 candidate and there were zero ambiguities.

```text
EXACT_REFERENCE=109/16384
EXACT_DECIMAL=0.00665283203125
SIMULATED_FP16=0.00732421875
ABSOLUTE_ERROR=11/16384
RELATIVE_ERROR_PERCENT=10.091743119266055
```

The relative error percentage is `100 × 11/109`. FP32 accumulation with FP16 output yields `0.00665283203125`. At index 15 the log shows `0.00665283` for both reference and CPU and `0.00732422` for the GPU in the 8,388,608-input run. For the separate `n=16` run, it reports mismatch counts, including 12 FP16 differences starting at index 4 and zero in the comparison with the variant requesting FP32.

## Discussion

Sequential FP16 accumulation is mathematically compatible with the reported value at the printed precision. For the reconstructed prefix, its result falls outside the composed bound of the sequential FP32 model with FP16 output under the evaluated assumptions. This supports incompatibility with that specific model. Equality of the printed value does not identify the kernel’s algorithm, effective precision or dispatch path. The results complement Khandelwal’s work and preserve its original experimental contribution.

## Threats to validity

Reconstruction depends on the observed decimal rule and on interpreting the 16 positions as FP16 words. Agreement between methods reduces decoder error risk, though both use the same record. Printing eight decimal places limits discrimination among models. Bytewise agreement establishes documentary identity. The log remains indirect evidence of physical execution. One backend, one prefix and a narrative review limit generalization.

## Limitations

The study covers addition and conversion within the qualified domain and simulation-based reproduction of an FP16 prefix. The full vector, BF16 reproduction, parallel reductions, alternative rounding modes and physical GPU reproduction fall outside the demonstrated scope. The kernel’s effective precision remains undetermined. GPUs remain necessary when the question requires observing physical behavior or the device implementation. Scientific originality remains unestablished.

## Code and data availability

The candidate package contains the CPU laboratory, synthetic vectors and reproduction instructions. The external sources are available from the pinned URLs below. The full GPU-run vector is outside the analyzed material.

- [cumsum_check.py](https://raw.githubusercontent.com/tech4biz-yasha/ai-chip-integrity/0ce195bad1be8dd3106a84156c415e8313054c37/results/evidence/cumsum_check.py) · SHA-256 `7a17e54a1a45f4b78dfd15da077ba8ea98dd1cdd65e011a387ae0db08814b3a3`
- [l40s_cumsum_check.txt](https://raw.githubusercontent.com/tech4biz-yasha/ai-chip-integrity/0ce195bad1be8dd3106a84156c415e8313054c37/results/evidence/l40s_cumsum_check.txt) · SHA-256 `dc8eb1a751c0d83aaec94abdcfb7c7d565351bc938626c7a298cc10de0156ca4`

[Reprodução / Reproduction](REPRODUCTION.md) · [Referências / References](REFERENCES.json)

## Conclusion

Two agreeing reconstructions and an independent arithmetic check support CPU numerical reproduction of a GPU-observed result within the studied scope. The result establishes compatibility with a sequential FP16 model. Physical validation and causal attribution remain separate questions.

## Acknowledgments and attribution

We acknowledge Yasha Khandelwal’s original contribution in observing and documenting the GPU cumsum discrepancy and publishing the script, log and input values. The case uses [ai-chip-integrity](https://github.com/tech4biz-yasha/ai-chip-integrity) at commit `0ce195bad1be8dd3106a84156c415e8313054c37`. Credit is attributed to the original experimental evidence.

## References

- IEEE. *IEEE Standard for Floating-Point Arithmetic*. 2019 · 754-2019. [IEEE](https://standards.ieee.org/ieee/754/6210/)
- Nicholas J. Higham. *The Accuracy of Floating Point Summation*. 1993 · DOI 10.1137/0914050. [HIGHAM](https://epubs.siam.org/doi/10.1137/0914050)
- William Kahan. *Further Remarks on Reducing Truncation Errors*. 1965 · DOI 10.1145/363707.363723. [KAHAN](https://convexoptimization.com/TOOLS/Kahan.pdf)
- Takeshi Ogita, Siegfried M. Rump, Shin’ichi Oishi. *Accurate Sum and Dot Product*. 2005 · DOI 10.1137/030601818. [OGITA](https://ogilab.w.waseda.jp/ogita/math/doc/2005_OgRuOi.pdf)
- Nicholas J. Higham, Theo Mary. *Mixed precision algorithms in numerical linear algebra*. 2022 · DOI 10.1017/S0962492922000022. [MIXED](https://www.cambridge.org/core/journals/acta-numerica/article/mixed-precision-algorithms-in-numerical-linear-algebra/43CA701BA29251B5790C653E66F46197)
- Guy L. Steele Jr., Jon L. White. *How to print floating-point numbers accurately*. 2004 · DOI 10.1145/989393.989431. [STEELE](https://doi.org/10.1145/989393.989431)
- Radford M. Neal. *Fast exact summation using small and large superaccumulators*. 2015. [NEAL](https://arxiv.org/abs/1505.05571)
- GNU MPFR project. *GNU MPFR manual*. 4.2.2. [MPFR](https://www.mpfr.org/mpfr-current/mpfr.html)
- John R. Hauser. *Berkeley SoftFloat Release 3e: Library Interface*. 2018-01-20 · 3e. [SOFTFLOAT](https://www.jhauser.us/arithmetic/SoftFloat-3/doc/SoftFloat.html)
- ExBLAS project. *ExBLAS — Exact (fast, accurate, and reproducible) BLAS library*. 1.0. [EXBLAS](https://github.com/riakymch/exblas)
- Sylvain Collange, David Defour, Stef Graillat, Roman Iakymchuk. *Numerical reproducibility for the parallel reduction on multi- and many-core architectures*. 2015 · DOI 10.1016/j.parco.2015.09.001. [PARALLEL](https://perso.lip6.fr/Stef.Graillat/papers/parco2015.pdf)
- James Demmel, Willow Ahrens, Hong Diep Nguyen. *Efficient Reproducible Floating Point Summation and BLAS*. 2016 · UCB/EECS-2016-121. [REPROBLAS](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-121.html)
- Nasrine Damouche, Matthieu Martel, Pavel Panchekha, Chen Qiu, Alex Sanchez-Stern, Zachary Tatlock. *Toward a Standard Benchmark Format and Suite for Floating-Point Analysis*. 2016. [FPBENCH](https://fptalks.org/nsv16-paper.pdf)
- Alexey Solovyev, Marek Baranowski, Ian Briggs, Charles Jacobsen, Zvonimir Rakamaric, Ganesh Gopalakrishnan. *Rigorous Estimation of Floating-Point Round-off Errors with Symbolic Taylor Expansions*. 2018 · DOI 10.1145/3230733. [FPTAYLOR](https://soarlab.org/publications/2018_toplas_sbbjrg/)
- Guillaume Melquiond. *Gappa User’s Guide*. [GAPPA](https://gappa.gitlabpages.inria.fr/gappa/)
- Pavel Panchekha, Alex Sanchez-Stern, James R. Wilcox, Zachary Tatlock. *Automatically Improving Accuracy for Floating Point Expressions*. 2015. [HERBIE](https://homes.cs.washington.edu/~ztatlock/599z-17sp/papers/herbie-panchekha-pldi15.pdf)
- Anwar Hossain Zahid, Ignacio Laguna, Wei Le. *Testing GPU Numerics: Finding Numerical Differences Between NVIDIA and AMD GPUs*. 2024-10-11 · arXiv v1 · DOI 10.48550/arXiv.2410.09172. [VARITY](https://arxiv.org/abs/2410.09172)
- John R. Hauser. *Berkeley TestFloat*. [TESTFLOAT](https://www.jhauser.us/arithmetic/TestFloat.html)
- PyTorch project. *Numerical accuracy*. 2.8. [PYTORCH](https://docs.pytorch.org/docs/2.8/notes/numerical_accuracy.html)
- Yasha Khandelwal. *ai-chip-integrity*. `0ce195bad1be8dd3106a84156c415e8313054c37`. [cumsum_check.py](https://raw.githubusercontent.com/tech4biz-yasha/ai-chip-integrity/0ce195bad1be8dd3106a84156c415e8313054c37/results/evidence/cumsum_check.py) · [l40s_cumsum_check.txt](https://raw.githubusercontent.com/tech4biz-yasha/ai-chip-integrity/0ce195bad1be8dd3106a84156c415e8313054c37/results/evidence/l40s_cumsum_check.txt)
