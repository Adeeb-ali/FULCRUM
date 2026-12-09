"""Where everything lives. Override with environment variables if you keep data or jobs elsewhere."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEANER = os.path.join(ROOT, 'cleaner')
BOARD = os.path.join(ROOT, 'board')
MODELS = os.path.join(ROOT, 'models')
JOBS = os.environ.get('FULCRUM_JOBS', os.path.join(ROOT, 'jobs'))            # work folders, one per cleaning job
DATA = os.environ.get('FULCRUM_DATA', os.path.join(ROOT, 'data'))            # datasets (only for training / tests)
GENERATED = os.path.join(ROOT, 'tests', 'generated')                          # scored test inputs made by tests/
REPORTS = os.path.join(ROOT, 'showcase', 'benchmarks')                        # training / comparison reports
