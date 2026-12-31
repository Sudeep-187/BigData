"""Plan a single trusted SELECT against tables in the verified benchmark manifest."""
import hashlib
from pathlib import Path
import sys

from tuner.common import CFG, MASTER, read, save, key
from tuner.plan import children, extract, register_tables
from tuner.resources import Config

# Fail closed on commands, writes, scripts, catalog-qualified relations and unknown nodes.
READ_NODES = {
    "Project", "Filter", "Aggregate", "Join", "Sort", "GlobalLimit", "LocalLimit",
    "Offset", "Distinct", "Union", "Except", "Intersect", "SubqueryAlias", "Window",
    "WithWindowDefinition", "UnresolvedHint", "RepartitionByExpression", "OneRowRelation",
    "UnresolvedSubqueryColumnAliases", "UnresolvedWith", "UnresolvedRelation",
}


def relations(node, aliases=frozenset()):
    kind = node.getClass().getSimpleName()
    if kind not in READ_NODES:
        raise ValueError(f"Unsupported SQL plan node {kind}. Use a single SELECT statement.")
    tables = set()
    if kind == "UnresolvedWith":
        for pair in children(node.cteRelations()):
            tables.update(relations(pair._2(), aliases))
            aliases = aliases | {pair._1().lower()}
    if kind == "UnresolvedRelation":
        parts = children(node.multipartIdentifier())
        if len(parts) != 1:
            raise ValueError("Use unqualified benchmark table names")
        if parts[0].lower() not in aliases:
            tables.add(parts[0].lower())
    for child in children(node.children()) + children(node.subqueries()):
        tables.update(relations(child, aliases))
    return tables


def lookup(m, names):
    if not names:
        raise ValueError("Query must read a benchmark table")
    tables = {}
    for name in sorted(names):
        matches = [(t, info) for source in m["sources"].values() for t, info in source["tables"].items()
                   if t.lower() == name]
        if len(matches) != 1:
            raise ValueError(f"Unknown or ambiguous benchmark table {name}")
        tables.update(matches)
    return tables


def main(request, result):
    from benchmarks.generate import manifest
    from pyspark.sql import SparkSession
    m = manifest()
    spec = read(request)
    if spec["version"] != m["version"]:
        raise ValueError("Manifest changed during planning")
    query = spec["query"]
    spark = SparkSession.builder.appName("BD08-file-plan").getOrCreate()
    try:
        sc = spark.sparkContext
        if sc.master != MASTER or sc.version != CFG["spark_version"]:
            raise ValueError("Unexpected Spark deployment")
        for k, v in Config(*CFG["reference"]).settings().items():
            if spark.conf.get(k) != v:
                raise ValueError("Wrong plan reference setting " + k)
        sc.setJobGroup("file-plan", "physical plan only")
        parsed = spark._jsparkSession.sessionState().sqlParser().parsePlan(query)
        tables = lookup(m, relations(parsed))
        register_tables(spark, tables)
        frame = spark.sql(query)
        graph = extract(frame._jdf.queryExecution().executedPlan())
        jobs = list(sc.statusTracker().getJobIdsForGroup("file-plan"))
        if jobs:
            raise ValueError("Unexpected jobs during planning")
        save(result, dict(sql_sha256=hashlib.sha256(query.encode()).hexdigest(), job_ids=jobs,
             graph=graph, graph_id=key(graph), workload=dict(tables=sorted(tables),
             input_bytes=sum(t["bytes"] for t in tables.values()))), exclusive=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
