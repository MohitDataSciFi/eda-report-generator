import pandas as pd
import numpy as np
import json
import os
import sys
import argparse
from datetime import datetime
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple, Union
import warnings
warnings.filterwarnings('ignore')

class DataProfiler:
    def __init__(self, file_path: str, output_dir: str = "eda_report", delimiter: str = ',', encoding: str = 'utf-8'):
        self.file_path = file_path
        self.output_dir = output_dir
        self.delimiter = delimiter
        self.encoding = encoding
        self.df = None
        self.report = {}
        self.column_profiles = {}
        self.correlations = {}
        self.missing_matrix = {}
        self.duplicates = 0
        self.file_info = {}
        self.generated_at = datetime.now().isoformat()
        
    def load_data(self) -> None:
        """Load CSV file with error handling."""
        try:
            self.df = pd.read_csv(self.file_path, delimiter=self.delimiter, encoding=self.encoding, low_memory=False)
            self.file_info = {
                'file_name': os.path.basename(self.file_path),
                'file_size_bytes': os.path.getsize(self.file_path),
                'rows': len(self.df),
                'columns': len(self.df.columns),
                'delimiter': self.delimiter,
                'encoding': self.encoding
            }
        except Exception as e:
            raise ValueError(f"Failed to load CSV: {str(e)}")
    
    def analyze_basic_stats(self) -> Dict[str, Any]:
        """Basic dataset statistics."""
        return {
            'rows': len(self.df),
            'columns': len(self.df.columns),
            'total_cells': self.df.size,
            'memory_usage_bytes': int(self.df.memory_usage(deep=True).sum()),
            'duplicate_rows': int(self.df.duplicated().sum()),
            'duplicate_percentage': round(float(self.df.duplicated().mean() * 100), 2),
            'missing_cells': int(self.df.isnull().sum().sum()),
            'missing_percentage': round(float(self.df.isnull().sum().sum() / self.df.size * 100), 2),
            'numeric_columns': int(self.df.select_dtypes(include=[np.number]).shape[1]),
            'categorical_columns': int(self.df.select_dtypes(include=['object', 'category']).shape[1]),
            'datetime_columns': int(self.df.select_dtypes(include=['datetime64']).shape[1]),
            'boolean_columns': int(self.df.select_dtypes(include=['bool']).shape[1]),
            'unique_rows': int(self.df.drop_duplicates().shape[0])
        }
    
    def analyze_column(self, col_name: str, series: pd.Series) -> Dict[str, Any]:
        """Analyze a single column."""
        profile = {
            'name': col_name,
            'dtype': str(series.dtype),
            'missing_count': int(series.isnull().sum()),
            'missing_percentage': round(float(series.isnull().mean() * 100), 2),
            'unique_count': int(series.nunique(dropna=True)),
            'unique_percentage': round(float(series.nunique(dropna=True) / max(len(series.dropna()), 1) * 100), 2),
            'memory_usage_bytes': int(series.memory_usage(deep=True))
        }
        
        # Non-null data
        non_null = series.dropna()
        
        if pd.api.types.is_numeric_dtype(series):
            profile['type'] = 'numeric'
            profile['mean'] = round(float(non_null.mean()), 4) if len(non_null) > 0 else None
            profile['std'] = round(float(non_null.std()), 4) if len(non_null) > 1 else None
            profile['min'] = round(float(non_null.min()), 4) if len(non_null) > 0 else None
            profile['max'] = round(float(non_null.max()), 4) if len(non_null) > 0 else None
            profile['median'] = round(float(non_null.median()), 4) if len(non_null) > 0 else None
            profile['q1'] = round(float(non_null.quantile(0.25)), 4) if len(non_null) > 0 else None
            profile['q3'] = round(float(non_null.quantile(0.75)), 4) if len(non_null) > 0 else None
            profile['iqr'] = round(float(non_null.quantile(0.75) - non_null.quantile(0.25)), 4) if len(non_null) > 0 else None
            profile['skewness'] = round(float(non_null.skew()), 4) if len(non_null) > 2 else None
            profile['kurtosis'] = round(float(non_null.kurtosis()), 4) if len(non_null) > 3 else None
            profile['zeros'] = int((non_null == 0).sum())
            profile['negative_count'] = int((non_null < 0).sum())
            profile['positive_count'] = int((non_null > 0).sum())
            
            # Outliers using IQR method
            if len(non_null) > 0:
                q1 = non_null.quantile(0.25)
                q3 = non_null.quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                outliers = non_null[(non_null < lower_bound) | (non_null > upper_bound)]
                profile['outlier_count'] = int(len(outliers))
                profile['outlier_percentage'] = round(float(len(outliers) / len(non_null) * 100), 2)
                profile['lower_bound'] = round(float(lower_bound), 4)
                profile['upper_bound'] = round(float(upper_bound), 4)
            else:
                profile['outlier_count'] = 0
                profile['outlier_percentage'] = 0.0
                profile['lower_bound'] = None
                profile['upper_bound'] = None
                
            # Histogram bins (approximate)
            if len(non_null) > 0:
                try:
                    hist, bin_edges = np.histogram(non_null, bins=min(10, len(non_null.unique())))
                    profile['histogram'] = {
                        'counts': hist.tolist(),
                        'bin_edges': [round(float(x), 4) for x in bin_edges]
                    }
                except:
                    profile['histogram'] = None
            else:
                profile['histogram'] = None
                
        elif pd.api.types.is_datetime64_any_dtype(series):
            profile['type'] = 'datetime'
            profile['min'] = non_null.min().isoformat() if len(non_null) > 0 else None
            profile['max'] = non_null.max().isoformat() if len(non_null) > 0 else None
            profile['range_days'] = (non_null.max() - non_null.min()).days if len(non_null) > 0 else None
            profile['most_common_year'] = non_null.dt.year.mode().iloc[0] if len(non_null) > 0 else None
            profile['most_common_month'] = non_null.dt.month.mode().iloc[0] if len(non_null) > 0 else None
            profile['most_common_weekday'] = non_null.dt.day_name().mode().iloc[0] if len(non_null) > 0 else None
            
        elif pd.api.types.is_bool_dtype(series):
            profile['type'] = 'boolean'
            profile['true_count'] = int(non_null.sum())
            profile['false_count'] = int((~non_null).sum())
            profile['true_percentage'] = round(float(non_null.mean() * 100), 2) if len(non_null) > 0 else None
            
        elif pd.api.types.is_categorical_dtype(series) or series.dtype == 'object':
            profile['type'] = 'categorical'
            profile['length_stats'] = {
                'min_length': int(non_null.astype(str).str.len().min()) if len(non_null) > 0 else None,
                'max_length': int(non_null.astype(str).str.len().max()) if len(non_null) > 0 else None,
                'mean_length': round(float(non_null.astype(str).str.len().mean()), 2) if len(non_null) > 0 else None
            }
            
            # Top values
            value_counts = non_null.value_counts()
            top_n = min(10, len(value_counts))
            profile['top_values'] = [
                {'value': str(val), 'count': int(cnt), 'percentage': round(float(cnt / len(non_null) * 100), 2)}
                for val, cnt in value_counts.head(top_n).items()
            ]
            
            # Cardinality
            profile['cardinality'] = {
                'high': len(value_counts) > 100,
                'medium': 10 < len(value_counts) <= 100,
                'low': len(value_counts) <= 10
            }
            
            # Check for empty strings
            empty_str = (non_null.astype(str).str.strip() == '').sum()
            profile['empty_string_count'] = int(empty_str)
            profile['empty_string_percentage'] = round(float(empty_str / len(non_null) * 100), 2) if len(non_null) > 0 else None
            
            # Check for whitespace-only
            whitespace = (non_null.astype(str).str.isspace()).sum()
            profile['whitespace_only_count'] = int(whitespace)
            
            # Check for special characters
            special_chars = non_null.astype(str).str.contains(r'[^\w\s]', regex=True).sum()
            profile['special_char_count'] = int(special_chars)
            
            # Check for numeric strings
            numeric_str = non_null.astype(str).str.match(r'^-?\d+\.?\d*$').sum()
            profile['numeric_string_count'] = int(numeric_str)
            
        else:
            profile['type'] = 'other'
            profile['sample_values'] = non_null.head(5).tolist()
        
        # Sample values
        profile['sample_values'] = non_null.head(5).tolist() if len(non_null) > 0 else []
        
        return profile
    
    def analyze_correlations(self) -> Dict[str, Any]:
        """Analyze correlations between numeric columns."""
        numeric_df = self.df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] < 2:
            return {}
        
        corr_matrix = numeric_df.corr()
        corr_dict = {}
        
        # Pearson correlations
        corr_dict['pearson'] = corr_matrix.round(4).to_dict()
        
        # Spearman correlations (if enough data)
        try:
            spearman = numeric_df.corr(method='spearman')
            corr_dict['spearman'] = spearman.round(4).to_dict()
        except:
            corr_dict['spearman'] = None
        
        # Find high correlations
        high_corr = []
        cols = corr_matrix.columns
        for i in range(len(cols)):
            for j in range(i+1, len(cols)):
                val = corr_matrix.iloc[i, j]
                if abs(val) > 0.7:
                    high_corr.append({
                        'col1': cols[i],
                        'col2': cols[j],
                        'correlation': round(float(val), 4)
                    })
        
        corr_dict['high_correlations'] = high_corr
        return corr_dict
    
    def analyze_missing_patterns(self) -> Dict[str, Any]:
        """Analyze missing data patterns."""
        missing = self.df.isnull()
        missing_matrix = missing.astype(int).to_dict()
        
        # Columns with missing data
        missing_cols = self.df.columns[self.df.isnull().any()].tolist()
        
        # Rows with missing data
        rows_with_missing = self.df[self.df.isnull().any(axis=1)]
        
        # Missing patterns
        patterns = {}
        if len(missing_cols) > 0:
            pattern_df = missing[missing_cols]
            pattern_counts = pattern_df.value_counts()
            patterns = [
                {
                    'pattern': {col: bool(val) for col, val in pattern.items()},
                    'count': int(cnt),
                    'percentage': round(float(cnt / len(self.df) * 100), 2)
                }
                for pattern, cnt in pattern_counts.head(10).items()
            ]
        
        return {
            'missing_columns': missing_cols,
            'rows_with_missing': int(len(rows_with_missing)),
            'rows_with_missing_percentage': round(float(len(rows_with_missing) / len(self.df) * 100), 2),
            'missing_matrix': missing_matrix,
            'patterns': patterns
        }
    
    def analyze_duplicates(self) -> Dict[str, Any]:
        """Analyze duplicate rows."""
        duplicates = self.df.duplicated()
        dup_count = int(duplicates.sum())
        
        # Get duplicate rows
        dup_rows = self.df[duplicates]
        
        # Duplicate patterns
        dup_patterns = []
        if dup_count > 0:
            dup_groups = self.df.groupby(self.df.columns.tolist()).size().reset_index(name='count')
            dup_groups = dup_groups[dup_groups['count'] > 1].sort_values('count', ascending=False)
            dup_patterns = [
                {
                    'row': row.drop('count').to_dict(),
                    'occurrences': int(row['count'])
                }
                for _, row in dup_groups.head(10).iterrows()
            ]
        
        return {
            'duplicate_count': dup_count,
            'duplicate_percentage': round(float(dup_count / len(self.df) * 100), 2),
            'duplicate_patterns': dup_patterns
        }
    
    def generate_report(self) -> Dict[str, Any]:
        """Generate the complete EDA report."""
        self.load_data()
        
        self.report = {
            'generated_at': self.generated_at,
            'file_info': self.file_info,
            'basic_stats': self.analyze_basic_stats(),
            'columns': {},
            'correlations': self.analyze_correlations(),
            'missing_data': self.analyze_missing_patterns(),
            'duplicates': self.analyze_duplicates()
        }
        
        # Analyze each column
        for col in self.df.columns:
            self.report['columns'][col] = self.analyze_column(col, self.df[col])
        
        # Data quality score
        quality_score = self.calculate_quality_score()
        self.report['data_quality_score'] = quality_score
        
        return self.report
    
    def calculate_quality_score(self) -> Dict[str, Any]:
        """Calculate overall data quality score."""
        scores = []
        details = []
        
        # Missing data score
        missing_pct = self.report['basic_stats']['missing_percentage']
        missing_score = max(0, 100 - missing_pct * 2)
        scores.append(missing_score)
        details.append({'category': 'Missing Data', 'score': round(missing_score, 2), 'weight': 0.3})
        
        # Duplicate score
        dup_pct = self.report['basic_stats']['duplicate_percentage']
        dup_score = max(0, 100 - dup_pct * 2)
        scores.append(dup_score)
        details.append({'category': 'Duplicates', 'score': round(dup_score, 2), 'weight': 0.2})
        
        # Uniqueness score (average unique percentage)
        unique_scores = []
        for col_profile in self.report['columns'].values():
            if col_profile['unique_percentage'] is not None:
                unique_scores.append(col_profile['unique_percentage'])
        if unique_scores:
            uniqueness_score = np.mean(unique_scores)
        else:
            uniqueness_score = 100
        scores.append(uniqueness_score)
        details.append({'category': 'Uniqueness', 'score': round(uniqueness_score, 2), 'weight': 0.2})
        
        # Completeness score (non-null percentage)
        completeness = 100 - missing_pct
        scores.append(completeness)
        details.append({'category': 'Completeness', 'score': round(completeness, 2), 'weight': 0.3})
        
        # Weighted average
        weights = [0.3, 0.2, 0.2, 0.3]
        overall = sum(s * w for s, w in zip(scores, weights))
        
        # Rating
        if overall >= 90:
            rating = 'Excellent'
        elif overall >= 75:
            rating = 'Good'
        elif overall >= 60:
            rating = 'Fair'
        elif overall >= 40:
            rating = 'Poor'
        else:
            rating = 'Critical'
        
        return {
            'overall_score': round(overall, 2),
            'rating': rating,
            'components': details
        }
    
    def save_report(self, format: str = 'json') -> str:
        """Save the report to file."""
        os.makedirs(self.output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        base_name = os.path.splitext(os.path.basename(self.file_path))[0]
        
        if format == 'json':
            output_file = os.path.join(self.output_dir, f"{base_name}_eda_{timestamp}.json")
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(self.report, f, indent=2, default=str)
        elif format == 'md':
            output_file = os.path.join(self.output_dir, f"{base_name}_eda_{timestamp}.md")
            self.save_markdown(output_file)
        elif format == 'html':
            output_file = os.path.join(self.output_dir, f"{base_name}_eda_{timestamp}.html")
            self.save_html(output_file)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        return output_file
    
    def save_markdown(self, file_path: str) -> None:
        """Save report as Markdown."""
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(f"# EDA Report for {self.report['file_info']['file_name']}\n\n")
            f.write(f"**Generated:** {self.report['generated_at']}\n\n")
            
            # File info
            f.write("## File Information\n\n")
            f.write("| Property | Value |\n|---|---|\n")
            for key, value in self.report['file_info'].items():
                f.write(f"| {key.replace('_', ' ').title()} | {value} |\n")
            
            # Basic stats
            f.write("\n## Basic Statistics\n\n")
            f.write("| Metric | Value |\n|---|---|\n")
            for key, value in self.report['basic_stats'].items():
                f.write(f"| {key.replace('_', ' ').title()} | {value} |\n")
            
            # Data quality
            f.write("\n## Data Quality Score\n\n")
            f.write(f"**Overall Score:** {self.report['data_quality_score']['overall_score']}/100\n\n")
            f.write(f"**Rating:** {self.report['data_quality_score']['rating']}\n\n")
            f.write("| Component | Score | Weight |\n|---|---|---|\n")
            for comp in self.report['data_quality_score']['components']:
                f.write(f"| {comp['category']} | {comp['score']} | {comp['weight']} |\n")
            
            # Column profiles
            f.write("\n## Column Profiles\n\n")
            for col_name, profile in self.report['columns'].items():
                f.write(f"### {col_name}\n\n")
                f.write(f"- **Type:** {profile['type']}\n")
                f.write(f"- **Dtype:** {profile['dtype']}\n")
                f.write(f"- **Missing:** {profile['missing_count']} ({profile['missing_percentage']}%)\n")
                f.write(f"- **Unique:** {profile['unique_count']} ({profile['unique_percentage']}%)\n")
                
                if profile['type'] == 'numeric':
                    f.write(f"- **Mean:** {profile['mean']}\n")
                    f.write(f"- **Std:** {profile['std']}\n")
                    f.write(f"- **Min:** {profile['min']}\n")
                    f.write(f"- **Max:** {profile['max']}\n")
                    f.write(f"- **Median:** {profile['median']}\n")
                    f.write(f"- **Q1:** {profile['q1']}\n")
                    f.write(f"- **Q3:** {profile['q3']}\n")
                    f.write(f"- **Outliers:** {profile['outlier_count']} ({profile['outlier_percentage']}%)\n")
                elif profile['type'] == 'categorical':
                    f.write(f"- **Cardinality:** {'High' if profile['cardinality']['high'] else 'Medium' if profile['cardinality']['medium'] else 'Low'}\n")
                    if 'top_values' in profile:
                        f.write("- **Top Values:**\n")
                        for tv in profile['top_values']:
                            f.write(f"  - {tv['value']}: {tv['count']} ({tv['percentage']}%)\n")
                elif profile['type'] == 'datetime':
                    f.write(f"- **Min:** {profile['min']}\n")
                    f.write(f"- **Max:** {profile['max']}\n")
                    f.write(f"- **Range (days):** {profile['range_days']}\n")
                
                f.write("\n")
            
            # Correlations
            if self.report['correlations']:
                f.write("\n## Correlations\n\n")
                if 'high_correlations' in self.report['correlations'] and self.report['correlations']['high_correlations']:
                    f.write("### High Correlations (>0.7)\n\n")
                    f.write("| Column 1 | Column 2 | Correlation |\n|---|---|---|\n")
                    for corr in self.report['correlations']['high_correlations']:
                        f.write(f"| {corr['col1']} | {corr['col2']} | {corr['correlation']} |\n")
                else:
                    f.write("No high correlations found.\n")
            
            # Missing data
            f.write("\n## Missing Data Patterns\n\n")
            f.write(f"- **Rows with missing data:** {self.report['missing_data']['rows_with_missing']} ({self.report['missing_data']['rows_with_missing_percentage']}%)\n")
            if self.report['missing_data']['patterns']:
                f.write("- **Top patterns:**\n")
                for pattern in self.report['missing_data']['patterns']:
                    cols = [col for col, missing in pattern['pattern'].items() if missing]
                    f.write(f"  - Missing {', '.join(cols)}: {pattern['count']} rows ({pattern['percentage']}%)\n")
            
            # Duplicates
            f.write("\n## Duplicate Analysis\n\n")
            f.write(f"- **Duplicate rows:** {self.report['duplicates']['duplicate_count']} ({self.report['duplicates']['duplicate_percentage']}%)\n")
            if self.report['duplicates']['duplicate_patterns']:
                f.write("- **Top duplicate patterns:**\n")
                for pattern in self.report['duplicates']['duplicate_patterns']:
                    f.write(f"  - Occurrences: {pattern['occurrences']}\n")
    
    def save_html(self, file_path: str) -> None:
        """Save report as HTML."""
        html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>EDA Report - {self.report['file_info']['file_name']}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
        h1 {{ color: #2c3e50; }}
        h2 {{ color: #34495e; border-bottom: 2px solid #3498db; padding-bottom: 5px; }}
        h3 {{ color: #2c3e50; }}
        table {{ border-collapse: collapse; width: 100%; margin-bottom: 20px; background-color: white; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #3498db; color: white; }}
        tr:nth-child(even) {{ background-color: #f2f2f2; }}
        .score {{ font-size: 24px; font-weight: bold; }}
        .excellent {{ color: green; }}
        .good {{ color: blue; }}
        .fair {{ color: orange; }}
        .poor {{ color: red; }}
        .critical {{ color: darkred; }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        .card {{ background: white; padding: 20px; margin-bottom: 20px; border-radius: 5px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }}
    </style>
</head>
<body>
<div class="container">
    <h1>EDA Report</h1>
    <p><strong>File:</strong> {self.report['file_info']['file_name']}</p>
    <p><strong>Generated:</strong> {self.report['generated_at']}</p>
    
    <div class="card">
        <h2>File Information</h2>
        <table>
            <tr><th>Property</th><th>Value</th></tr>
            {''.join(f'<tr><td>{k.replace("_", " ").title()}</td><td>{v}</td></tr>' for k, v in self.report['file_info'].items())}
        </table>
    </div>
    
    <div class="card">
        <h2>Basic Statistics</h2>
        <table>
            <tr><th>Metric</th><th>Value</th></tr>
            {''.join(f'<tr><td>{k.replace("_", " ").title()}</td><td>{v}</td></tr>' for k, v in self.report['basic_stats'].items())}
        </table>
    </div>
    
    <div class="card">
        <h2>Data Quality Score</h2>
        <p class="score {self.report['data_quality_score']['rating'].lower()}">{self.report['data_quality_score']['overall_score']}/100 - {self.report['data_quality_score']['rating']}</p>
        <table>
            <tr><th>Component</th><th>Score</th><th>Weight</th></tr>
            {''.join(f'<tr><td>{c["category"]}</td><td>{c["score"]}</td><td>{c["weight"]}</td></tr>' for c in self.report['data_quality_score']['components'])}
        </table>
    </div>
    
    <div class="card">
        <h2>Column Profiles</h2>
        {self._columns_to_html()}
    </div>
    
    <div class="card">
        <h2>Correlations</h2>
        {self._correlations_to_html()}
    </div>
    
    <div class="card">
        <h2>Missing Data</h2>
        <p>Rows with missing data: {self.report['missing_data']['rows_with_missing']} ({self.report['missing_data']['rows_with_missing_percentage']}%)</p>
        {self._missing_to_html()}
    </div>
    
    <div class="card">
        <h2>Duplicates</h2>
        <p>Duplicate rows: {self.report['duplicates']['duplicate_count']} ({self.report['duplicates']['duplicate_percentage']}%)</p>
    </div>
</div>
</body>
</html>"""
        
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(html)
    
    def _columns_to_html(self) -> str:
        """Generate HTML for column profiles."""
        html = ""
        for col_name, profile in self.report['columns'].items():
            html += f"<h3>{col_name}</h3>"
            html += f"<p><strong>Type:</strong> {profile['type']} | <strong>Dtype:</strong> {profile['dtype']} | "
            html += f"<strong>Missing:</strong> {profile['missing_count']} ({profile['missing_percentage']}%) | "
            html += f"<strong>Unique:</strong> {profile['unique_count']} ({profile['unique_percentage']}%)</p>"
            
            if profile['type'] == 'numeric':
                html += "<table><tr><th>Statistic</th><th>Value</th></tr>"
                for stat in ['mean', 'std', 'min', 'max', 'median', 'q1', 'q3', 'iqr', 'skewness', 'kurtosis']:
                    if profile.get(stat) is not None:
                        html += f"<tr><td>{stat.title()}</td><td>{profile[stat]}</td></tr>"
                html += f"<tr><td>Outliers</td><td>{profile['outlier_count']} ({profile['outlier_percentage']}%)</td></tr>"
                html += "</table>"
            elif profile['type'] == 'categorical' and 'top_values' in profile:
                html += "<table><tr><th>Value</th><th>Count</th><th>Percentage</th></tr>"
                for tv in profile['top_values']:
                    html += f"<tr><td>{tv['value']}</td><td>{tv['count']}</td><td>{tv['percentage']}%</td></tr>"
                html += "</table>"
            elif profile['type'] == 'datetime':
                html += f"<p>Min: {profile['min']} | Max: {profile['max']} | Range: {profile['range_days']} days</p>"
        return html
    
    def _correlations_to_html(self) -> str:
        """Generate HTML for correlations."""
        if not self.report['correlations']:
            return "<p>No numeric columns for correlation analysis.</p>"
        
        html = ""
        if 'high_correlations' in self.report['correlations'] and self.report['correlations']['high_correlations']:
            html += "<h3>High Correlations (&gt;0.7)</h3>"
            html += "<table><tr><th>Column 1</th><th>Column 2</th><th>Correlation</th></tr>"
            for corr in self.report['correlations']['high_correlations']:
                html += f"<tr><td>{corr['col1']}</td><td>{corr['col2']}</td><td>{corr['correlation']}</td></tr>"
            html += "</table>"
        else:
            html += "<p>No high correlations found.</p>"
        return html
    
    def _missing_to_html(self) -> str:
        """Generate HTML for missing data patterns."""
        if not self.report['missing_data']['patterns']:
            return "<p>No missing data patterns found.</p>"
        
        html = "<h3>Top Missing Patterns</h3><table><tr><th>Pattern</th><th>Count</th><th>Percentage</th></tr>"
        for pattern in self.report['missing_data']['patterns']:
            cols = [col for col, missing in pattern['pattern'].items() if missing]
            html += f"<tr><td>{', '.join(cols) if cols else 'No missing'}</td><td>{pattern['count']}</td><td>{pattern['percentage']}%</td></tr>"
        html += "</table>"
        return html

def main():
    parser = argparse.ArgumentParser(description='Auto-generate EDA report for CSV files')
    parser.add_argument('file', help='Path to CSV file')
    parser.add_argument('-o', '--output', default='eda_report', help='Output directory (default: eda_report)')
    parser.add_argument('-f', '--format', choices=['json', 'md', 'html'], default='json', help='Output format (default: json)')
    parser.add_argument('-d', '--delimiter', default=',', help='CSV delimiter (default: ,)')
    parser.add_argument('-e', '--encoding', default='utf-8', help='File encoding (default: utf-8)')
    
    args = parser.parse_args()
    
    try:
        profiler = DataProfiler(
            file_path=args.file,
            output_dir=args.output,
            delimiter=args.delimiter,
            encoding=args.encoding
        )
        
        print(f"Analyzing {args.file}...")
        profiler.generate_report()
        
        output_file = profiler.save_report(args.format)
        print(f"Report saved to: {output_file}")
        print(f"Data Quality Score: {profiler.report['data_quality_score']['overall_score']}/100 ({profiler.report['data_quality_score']['rating']})")
        
    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        sys.exit(1)

if __name__ == '__main__':
    main()