"""qcoverage: a mathematical framework for questionnaire coverage in social media.

Modules map one-to-one onto sections of the manuscript:
    data        -> data loading and the data contract (Section 2.7, step 0)
    evaluation  -> classification agreement with human labels (revised Table 4)
    coverage    -> Task 1, coverage metrics (Section 2.5.1-2.5.2)
    entropy     -> Task 2, information-theoretic balance (Section 2.5.3)
    models      -> Task 3, cumulative coverage models (Sections 2.5.4-2.5.5)
    bootstrap   -> Task 4, user-level uncertainty (Section 2.5.6)
    figures     -> all figures
    cli         -> one command per step, `qcoverage all` runs everything
"""

__version__ = "1.0.0"
