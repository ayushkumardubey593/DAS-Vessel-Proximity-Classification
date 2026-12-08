
import os
import sys
import subprocess

# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PROJECT_MODULES = [
    ("Preprocessing", "preprocessing.py"),
    ("Feature Analysis", "feature_analysis.py"),
    ("Markov Analysis", "markov_analysis.py"),
    ("Model Evaluation", "evaluation.py"),
    ("Visualization", "visualization.py")
]


# ==========================================================
# 2. CHECK REQUIRED INPUT FILES
# ==========================================================

required_files = [
    "output/features.npy",
    "output/labels.npy"
]

print("=" * 65)
print("UNDERWATER CABLE VESSEL PROXIMITY DETECTION")
print("MAIN PROJECT EXECUTION")
print("=" * 65)

for file_path in required_files:

    full_path = os.path.join(BASE_DIR, file_path)

    if not os.path.exists(full_path):
        print(f"\nERROR: Required file not found: {file_path}")
        print("Please generate the dataset features and labels first.")
        sys.exit(1)


# ==========================================================
# 3. EXECUTE PROJECT MODULES
# ==========================================================

for step_number, (module_name, script_name) in enumerate(
    PROJECT_MODULES, start=1
):

    script_path = os.path.join(BASE_DIR, script_name)

    print("\n")
    print("=" * 65)
    print(f"STEP {step_number}: {module_name.upper()}")
    print("=" * 65)

    if not os.path.isfile(script_path):
        print(f"ERROR: {script_name} was not found.")
        sys.exit(1)

    try:

        result = subprocess.run(
            [sys.executable, script_path],
            cwd=BASE_DIR,
            check=True
        )

        print(f"\n{module_name} completed successfully.")

    except subprocess.CalledProcessError as error:

        print("\n" + "=" * 65)
        print(f"PROJECT STOPPED: {module_name} FAILED")
        print("=" * 65)

        print("Script:", script_name)
        print("Exit code:", error.returncode)

        sys.exit(error.returncode)

    except KeyboardInterrupt:

        print("\nProject execution stopped by user.")
        sys.exit(1)


# ==========================================================
# 4. PROJECT COMPLETION
# ==========================================================

print("\n")
print("=" * 65)
print("ALL PROJECT MODULES COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nCompleted modules:")

for step_number, (module_name, script_name) in enumerate(
    PROJECT_MODULES, start=1
):

    print(f"{step_number}. {module_name} ({script_name})")

print("\nOutput folders:")
print("- output/preprocessed/")
print("- output/evaluation/")
print("- output/visualizations/")

print("\nPROJECT EXECUTION FINISHED.")
print("=" * 65)
