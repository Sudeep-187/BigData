from pyspark.sql import SparkSession
from tuner.common import CFG, MASTER

spark = SparkSession.builder.appName("BD08-M2-SUM").getOrCreate()
try:
    sc = spark.sparkContext
    assert sc.master == MASTER and sc.version == CFG["spark_version"]
    result = spark.range(1000).groupBy().sum("id").first()[0]
    assert result == 499500
    assert sc._jsc.sc().getExecutorMemoryStatus().size() >= 2
    print(f"BD08_PYTHON_RESULT={result} master={sc.master} app={sc.applicationId} version={sc.version}")
finally:
    spark.stop()
