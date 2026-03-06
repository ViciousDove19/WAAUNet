import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
from scipy.stats.mstats import kruskalwallis
from statsmodels.stats.anova import anova_lm
from statsmodels.formula.api import ols
from pingouin import normality, pairwise_tests
import matplotlib.pyplot as plt
import seaborn as sns

def compare_radiomics_distributions(df, feature_cols, group_col='dataset_source', alpha=0.05, fdr_method='fdr_bh'):
    
    groups = df[group_col].unique()
    print(f"Comparing across groups: {groups}")
    
    results = []
    
    for feature in feature_cols:
        if df[feature].isnull().any():
            print(f"Skipping {feature} due to missing values")
            continue
            
        # 1. Omnibus test: Kruskal-Wallis 
        kw_stat, kw_p = kruskalwallis(*(df[df[group_col]==g][feature].values for g in groups))
        
        # Effect size for KW: eta-squared 
        all_data = df[feature].values
        ranks = stats.rankdata(all_data)
        group_means_rank = [np.mean(ranks[df[group_col]==g]) for g in groups]
        n_per_group = [len(df[df[group_col]==g]) for g in groups]
        H = kw_stat  # Kruskal-Wallis statistic
        N_total = len(all_data)
        eta2_kw = (H - len(groups) + 1) / (N_total - 1)  
        
        # 2. Normality check 
        norm_results = normality(df, dv=feature, group=group_col, alpha=alpha)
        prop_normal = (norm_results['normal'].sum() / len(groups))
        
        # 3. ANOVA if all groups normal 
        anova_p = np.nan
        if prop_normal == 1.0:
            model = ols(f'{feature} ~ C({group_col})', data=df).fit()
            anova_table = anova_lm(model, typ=2)
            anova_p = anova_table['PR(>F)'][0]
            f_stat = anova_table['F'][0]
            eta2_anova = f_stat / (f_stat + df['Residuals'].sum() / len(all_data))  # partial eta^2 approx
        else:
            eta2_anova = np.nan
        
        # Store results
        results.append({
            'feature': feature,
            'kw_p': kw_p,
            'kw_eta2': eta2_kw,
            'kw_significant': kw_p < alpha,
            'prop_groups_normal': prop_normal,
            'anova_p': anova_p,
            'anova_eta2': eta2_anova
        })
    
    results_df = pd.DataFrame(results)
    
    # 4. Multiple testing correction on KW p-values
    reject, qvals, _, _ = multipletests(results_df['kw_p'], alpha=alpha, method=fdr_method)
    results_df['kw_q'] = qvals
    results_df['kw_signif_FDR'] = reject
    
    # 5. Decisions: significant AND moderate effect (eta2 >= 0.06)
    results_df['selected'] = (results_df['kw_signif_FDR']) & (results_df['kw_eta2'] >= 0.06)
    
    # Summary
    n_features = len(results_df)
    n_sig_fdr = results_df['kw_signif_FDR'].sum()
    n_selected = results_df['selected'].sum()
    print(f"\nSummary (n={n_features} features):")
    print(f"- KW significant (FDR q<0.05): {n_sig_fdr} ({100*n_sig_fdr/n_features:.1f}%)")
    print(f"- Selected (FDR + eta2>=0.06): {n_selected} ({100*n_selected/n_features:.1f}%)")
    
    return results_df

def visualize_selected_features(df, results_df, feature_cols, group_col='dataset_source', top_n=10):
    selected_features = results_df[results_df['selected']]['feature'].head(top_n).tolist()
    
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    axes = axes.ravel()
    
    for i, feat in enumerate(selected_features):
        if i >= len(axes):
            break
        sns.violinplot(data=df, x=group_col, y=feat, ax=axes[i])
        axes[i].set_title(f"{feat}\n(q={results_df[results_df.feature==feat]['kw_q'].iloc[0]:.2e}, η²={results_df[results_df.feature==feat]['kw_eta2'].iloc[0]:.3f})")
    
    plt.tight_layout()
    plt.show()