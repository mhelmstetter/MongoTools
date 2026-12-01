"""
MongoDB Query Performance Summary Module

This module provides functions for analyzing MongoDB query statistics
and generating performance summaries and visualizations.
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
from typing import List, Dict, Any, Set


def extract_match_fields(pipeline: List[Dict[str, Any]]) -> List[str]:
    """
    Extract fields used in $match stages of an aggregation pipeline
    
    Args:
        pipeline: MongoDB aggregation pipeline list
        
    Returns:
        List of field names used in $match stages
    """
    match_fields = []
    
    def extract_fields_from_expr(expr, parent_path=''):
        if isinstance(expr, dict):
            for key, value in expr.items():
                if key == '$and' or key == '$or':
                    # Handle logical operators
                    for item in value:
                        extract_fields_from_expr(item, parent_path)
                elif key.startswith('$'):
                    # Skip operators without extracting them
                    if isinstance(value, dict):
                        extract_fields_from_expr(value, parent_path)
                else:
                    # This is a field
                    current_path = f"{parent_path}.{key}" if parent_path else key
                    match_fields.append(current_path)
                    # Continue checking nested fields
                    if isinstance(value, dict):
                        extract_fields_from_expr(value, current_path)
        elif isinstance(expr, list):
            for item in expr:
                extract_fields_from_expr(item, parent_path)
    
    if isinstance(pipeline, list):
        for stage in pipeline:
            if isinstance(stage, dict) and '$match' in stage:
                extract_fields_from_expr(stage['$match'])
    
    return list(set(match_fields))


def display_performance_summary(query_stats: List[Dict[str, Any]]) -> None:
    """
    Display a summary table of query performance statistics
    
    Args:
        query_stats: List of MongoDB query statistic documents
    """
    if not query_stats:
        st.info("No query statistics available for summary.")
        return
    
    # Prepare data for the performance summary table
    summary_data = []
    
    for entry in query_stats:
        query_shape = entry['key']['queryShape']
        command = query_shape.get('command', 'Unknown')
        metrics = entry.get('metrics', {})
        
        # Extract match fields for aggregation pipelines
        match_fields = []
        if command == 'aggregate' and 'pipeline' in query_shape:
            match_fields = extract_match_fields(query_shape['pipeline'])
        elif command == 'find' and 'filter' in query_shape:
            match_fields = extract_match_fields([{'$match': query_shape['filter']}])
        
        # Calculate average execution time
        avg_exec_time = 0
        if 'totalExecMicros' in metrics and 'execCount' in metrics:
            total_exec = metrics['totalExecMicros'].get('sum', 0)
            exec_count = metrics.get('execCount', 1)
            avg_exec_time = round(total_exec / exec_count / 1000, 2)  # Convert to milliseconds
        
        # Calculate average docs examined per returned
        docs_examined_per_returned = 0
        if 'docsReturned' in metrics and 'docsExamined' in metrics:
            docs_returned = metrics['docsReturned'].get('sum', 0)
            docs_examined = metrics['docsExamined'].get('sum', 0)
            if docs_returned > 0:
                docs_examined_per_returned = round(docs_examined / docs_returned, 2)
        
        # Get execution count
        exec_count = metrics.get('execCount', 0)
        
        # Get latest execution time
        last_exec_time = metrics.get('lastExecutionMicros', 0) / 1000  # Convert to milliseconds
        
        # Get working time (CPU usage)
        working_time = metrics.get('workingTimeMillis', {}).get('sum', 0)
        
        # Check if query used a sort stage
        has_sort = metrics.get('hasSortStage', {}).get('true', 0) > 0 if 'hasSortStage' in metrics else False
        
        # Check if query used disk
        used_disk = metrics.get('usedDisk', {}).get('true', 0) > 0 if 'usedDisk' in metrics else False
        
        # Get first and last seen timestamps
        first_seen = metrics.get('firstSeenTimestamp', 'N/A')
        last_seen = metrics.get('latestSeenTimestamp', 'N/A')
        
        # Create summary entry
        summary_entry = {
            'Command': command,
            'Fields': ", ".join(match_fields) if match_fields else "N/A",
            'Exec Count': exec_count,
            'Avg Exec Time (ms)': avg_exec_time,
            'Last Exec Time (ms)': last_exec_time,
            'Docs Examined/Returned': docs_examined_per_returned,
            'Used Sort': 'Yes' if has_sort else 'No',
            'Used Disk': 'Yes' if used_disk else 'No',
            'First Seen': first_seen,
            'Last Seen': last_seen,
            'Query Details': entry  # Store full entry for details view
        }
        
        summary_data.append(summary_entry)
    
    # Sort by average execution time (descending)
    summary_data.sort(key=lambda x: x['Avg Exec Time (ms)'], reverse=True)
    
    # Create a DataFrame for display
    df = pd.DataFrame(summary_data)
    
    # Drop the Query Details column for display
    display_df = df.drop(columns=['Query Details']) if 'Query Details' in df.columns else df
    
    # Display the summary table
    st.dataframe(display_df)
    
    # Add a section for detailed statistics
    st.subheader("Execution Time Analysis")
    
    # Create columns for metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        # Calculate total number of executions
        total_execs = sum(entry['Exec Count'] for entry in summary_data)
        st.metric(label="Total Query Executions", value=total_execs)
        
    with col2:
        # Calculate average execution time across all queries
        if total_execs > 0:
            avg_time = sum(entry['Avg Exec Time (ms)'] * entry['Exec Count'] for entry in summary_data) / total_execs
            st.metric(label="Average Execution Time (ms)", value=round(avg_time, 2))
            
    with col3:
        # Find the slowest query
        if summary_data:
            slowest_query = max(summary_data, key=lambda x: x['Avg Exec Time (ms)'])
            st.metric(label="Slowest Query (ms)", value=round(slowest_query['Avg Exec Time (ms)'], 2))
    
    # Create a chart of the top 5 slowest queries
    if len(summary_data) > 0:
        st.subheader("Top 5 Slowest Queries")
        
        # Get the top 5 slowest queries
        top_5_slowest = sorted(summary_data, key=lambda x: x['Avg Exec Time (ms)'], reverse=True)[:5]
        
        # Create a bar chart
        fig, ax = plt.subplots(figsize=(10, 5))
        
        # Generate labels that summarize the query
        labels = []
        for entry in top_5_slowest:
            if entry['Fields'] != "N/A":
                label = f"{entry['Command']} ({entry['Fields'][:20]}{'...' if len(entry['Fields']) > 20 else ''})"
            else:
                # Try to get a snippet from the query shape
                query_details = entry['Query Details']
                query_shape = query_details['key']['queryShape']
                if 'filter' in query_shape:
                    fields = list(query_shape['filter'].keys())[:2]
                    label = f"{entry['Command']} ({', '.join(fields)}{'...' if len(fields) >= 2 else ''})"
                elif 'pipeline' in query_shape and query_shape['pipeline']:
                    label = f"{entry['Command']} (pipeline:{len(query_shape['pipeline'])} stages)"
                else:
                    label = f"{entry['Command']} (no fields)"
            labels.append(label)
        
        # Create the bar chart
        ax.barh(labels, [entry['Avg Exec Time (ms)'] for entry in top_5_slowest])
        ax.set_xlabel('Average Execution Time (ms)')
        ax.set_title('Top 5 Slowest Queries')
        
        # Display the chart
        st.pyplot(fig)
        
    # Create a histogram of execution times
    if len(summary_data) > 1:
        st.subheader("Distribution of Query Execution Times")
        
        exec_times = [entry['Avg Exec Time (ms)'] for entry in summary_data]
        
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(exec_times, bins=min(20, len(exec_times)), alpha=0.7)
        ax.set_xlabel('Average Execution Time (ms)')
        ax.set_ylabel('Number of Queries')
        ax.set_title('Distribution of Query Execution Times')
        
        st.pyplot(fig)
        
    # Most frequently used fields in match expressions
    if summary_data:
        st.subheader("Most Common Query Fields")
        
        all_fields = []
        for entry in summary_data:
            if entry['Fields'] != "N/A":
                all_fields.extend(entry['Fields'].split(", "))
                
        if all_fields:
            field_counts = Counter(all_fields)
            
            # Display top 10 fields
            field_data = [{"Field": field, "Count": count} for field, count in field_counts.most_common(10)]
            
            if field_data:
                field_df = pd.DataFrame(field_data)
                
                # Create a bar chart of field usage
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.barh(field_df['Field'], field_df['Count'])
                ax.set_xlabel('Number of Queries Using Field')
                ax.set_title('Top 10 Most Common Query Fields')
                
                st.pyplot(fig)

