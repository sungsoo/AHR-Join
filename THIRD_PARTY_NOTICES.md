# Third-party notices

- **Data.** BindingDB_Kd and DAVIS (Therapeutics Data Commons exports) and WD50K are downloaded at run time and keep their own licences.
  The four pairs of sources (DBLP-ACM, DBLP-Scholar, Amazon-Google, Abt-Buy) come from the pages of the DeepMatcher project, based on the
  collection of the database group in Leipzig. We found no licence statement on the pages from which we obtained them. None of these files is
  redistributed here; consult the original providers before you reuse them. Result files contain identifiers of records and, for nine DAVIS
  molecules, structure strings.
- **Fonts.** `fonts/` holds Gentium Book Basic (SIL International) under the SIL Open Font License 1.1; see `fonts/OFL.txt`.
- **Methods reimplemented from papers and public code.** `b_policies.py` follows Algorithm 4 of SUPG (Kang et al., PVLDB 2020) and, as a separate
  variant, the conventions of its public code; `gate_supg.py` compares ours with that code, which the user must obtain. The betting test of
  BARGAIN (Zeighami et al., 2025) follows the paper and its public code (MIT licence according to its repository). No file of either project is included.
- **Python packages** are installed from PyPI at the versions in `requirements-repro.txt` and `requirements-tools.txt` and keep their own licences.
