from pyspark.sql import SparkSession
from benchmarks.generate import manifest
from tuner.common import CFG, MASTER
from tuner.plan import capture
from tuner.resources import Config


def main():
    m = manifest()
    spark = SparkSession.builder.appName("BD08-plan-metadata-only").getOrCreate()
    try:
        sc = spark.sparkContext
        if sc.master != MASTER or sc.version != CFG["spark_version"]:
            raise ValueError("Unexpected cluster")
        for key, required in Config(*CFG["reference"]).settings().items():
            if spark.conf.get(key) != required:
                raise ValueError(f"{key} expected {required}, found {spark.conf.get(key)}")
        sc.setLogLevel("WARN")
        for name in sorted(m["workloads"]):
            print(capture(spark, m, name), flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
