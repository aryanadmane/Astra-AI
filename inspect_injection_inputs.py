from pathlib import Path
import inspect
import pandas as pd

print("=" * 70)
print("ASTRA-AI: INJECTION-RECOVERY PREPARATION")
print("=" * 70)

files = [
    Path(r"09_Results\module_tests\detrending\combined_spoc_detrended.csv"),
    Path(r"05_Lightcurve_Analysis\transit_verification\combined_spoc_lightcurve.csv"),
]

for path in files:
    print("\nFILE:", path)
    print("EXISTS:", path.exists())

    if path.exists():
        df = pd.read_csv(path)
        print("SHAPE:", df.shape)
        print("COLUMNS:", df.columns.tolist())
        print("FIRST THREE ROWS:")
        print(df.head(3).to_string(index=False))

print("\n" + "=" * 70)
print("MODULE FUNCTION SIGNATURES")
print("=" * 70)

modules = [
    ("src.bls_search", ["run_bls_search", "search_transits", "perform_bls_search"]),
    ("src.detrending", ["detrend_lightcurve"]),
]

for module_name, candidates in modules:
    print("\nMODULE:", module_name)

    try:
        module = __import__(module_name, fromlist=["*"])

        for name in candidates:
            function = getattr(module, name, None)
            if callable(function):
                print(name, inspect.signature(function))
                print(inspect.getdoc(function))

    except Exception as exc:
        print("IMPORT ERROR:", repr(exc))

print("\nPREPARATION DIAGNOSTIC COMPLETED")
