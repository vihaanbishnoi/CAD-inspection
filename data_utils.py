import pandas as pd




def load_and_clean_timeseries(
   file,
   time_col,
   index_cols,
   selected_cols
):
   """
   Loads CSV and prepares time-series data.
   Supports both single-entity and multi-entity datasets.
   """


   df = pd.read_csv(file)


   # Convert time column to datetime
   df[time_col] = pd.to_datetime(df[time_col])


   # --------------------------------------------------
   # CASE 1: Multi-entity time series (grouped)
   # --------------------------------------------------
   if len(index_cols) > 0:


       # Set multi-index (entity + time)
       df = df.set_index(index_cols + [time_col]).sort_index()


       def interpolate_per_entity(group):
           # Reset entity index, keep time index
           group = group.reset_index(level=index_cols)


           # Time-based interpolation
           group = group.interpolate(method="time")


           # Restore multi-index
           group = group.set_index(index_cols, append=True)
           group = group.reorder_levels(index_cols + [time_col])


           return group


       df = (
           df[selected_cols]
           .groupby(level=index_cols)
           .apply(interpolate_per_entity)
           .dropna()
       )


   # --------------------------------------------------
   # CASE 2: Single time series (no grouping)
   # --------------------------------------------------
   else:
       df = (
           df
           .set_index(time_col)
           .sort_index()
       )


       # Interpolate directly
       df = (
           df[selected_cols]
           .interpolate(method="time")
           .dropna()
       )


   return df