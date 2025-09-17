import pandas as pd
from tqdm.auto import tqdm


class CalcMethods:
    def __init__(self) -> None:
        self.list_of_methods = []
        self.common_features = []

    def calc_methods(self, methods: list[str] | str = 'all'):
        results = {}
        if methods == 'all':
            methods = self.list_of_methods

        for method in tqdm(methods):
            if hasattr(self, f"calc_{method}"):
                try:
                    results[method] = getattr(self, f"calc_{method}")()
                    print(f'Calculated {method}. ')
                except Exception as e:
                    print(f"Error occurred while calculating {method}: {e}.")

        return self._create_full_res_df(results)
    
    def _create_full_res_df(self, results: dict[str, pd.DataFrame]):
        res_df = pd.DataFrame(index=self.common_features)

        for _, test_res_df in results.items():
            result_indexed = test_res_df.set_index('feature')

            for col in result_indexed.columns:
                res_df[col] = result_indexed[col]

        return res_df