# Databricks notebook source
# MAGIC %md # Task: cutting_plan (stand-in) — per-coil severity summary -> steeldefect.coil_severity_summary
# MAGIC A stand-in for the P3 cutting step (see the header of databricks.yml): it aggregates
# MAGIC the scored severities per coil and solves no cutting plan. Its scrap and yield
# MAGIC columns are proxies from the mean severity, not the area fractions of a plan, so it
# MAGIC writes its own table: steeldefect.cutting_plans holds the plans of
# MAGIC datamining/databricks/02_cutting_plan.py, with their DDL schema.

# COMMAND ----------
# MAGIC %run ./nb_common

# COMMAND ----------

plan = (spark.table(TABLE).where("defect_kind='local'")
        .groupBy("coil_id", "line_id")
        .agg(F.count("*").alias("n_defects"),
             F.avg("severity").alias("mean_sev"),
             F.expr("percentile_approx(severity, 0.9)").alias("p90_sev"),
             F.first("coil_length_m").alias("coil_length_m")))
plan = (plan
        .withColumn("scrap_frac", F.least(F.lit(1.0), F.coalesce("mean_sev", F.lit(0.0))))
        .withColumn("yield_frac", F.lit(1.0) - F.col("scrap_frac"))
        .withColumn("created_ts", F.current_timestamp()))
(plan.write.format("delta").mode("overwrite")
     .option("overwriteSchema", "true").saveAsTable("steeldefect.coil_severity_summary"))
print("coil_severity_summary rows", spark.table("steeldefect.coil_severity_summary").count())
