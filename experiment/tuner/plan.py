"""Convert JVM SparkPlan structures to a DAG. Store unedited text separately."""
from .common import RESULTS, CFG, DATA, key, read, save, digest


def directory(version, template):
    return RESULTS / "plans" / version / template


def add_tables(spark, manifest, name):
    spec = manifest["workloads"][name]
    tables = manifest["sources"][spec["family"]]["tables"]
    register_tables(spark, {table: tables[table] for table in spec["tables"]})
    sql = DATA / "sql" / (name + ".spark.sql")
    if digest(sql) != spec["sql_sha256"]["spark"]:
        raise ValueError("Template SQL changed")
    return spark.sql(sql.read_text())


def register_tables(spark, tables):
    import pyarrow.parquet as pq
    for table, info in tables.items():
        path = DATA / info["file"]
        columns = pq.read_schema(path).names  # footer metadata only
        schema = ", ".join(f"{col} {info['schema'][col].replace('VARCHAR','STRING')}" for col in columns)
        spark.read.schema(schema).parquet(str(path)).createOrReplaceTempView(table)


def stats(plan):
    link = plan.logicalLink()
    values = {"rows": None, "bytes": None}
    if link.isDefined():
        estimate = link.get().stats()
        size = int(str(estimate.sizeInBytes()))
        if 0 <= size < 2**63-1:
            values["bytes"] = size
        if estimate.rowCount().isDefined():
            rows = int(str(estimate.rowCount().get()))
            if 0 <= rows < 2**63-1:
                values["rows"] = rows
    return values


def children(seq):
    return [seq.apply(i) for i in range(seq.size())]


def extract(root):
    nodes, edges, seen = [], [], {}

    def visit(op, depth):
        oid = op.id()
        if oid in seen:
            return seen[oid]
        idx = len(nodes)
        seen[oid] = idx
        kind = op.getClass().getSimpleName().removesuffix("Exec")
        if kind == "AdaptiveSparkPlan":
            raise ValueError("Reference must be pre-action with adaptive execution disabled")
        join = op.joinType().sql() if kind in (
            "BroadcastHashJoin", "SortMergeJoin", "ShuffledHashJoin", "BroadcastNestedLoopJoin"
        ) else None
        nodes.append(dict(op=kind, join=join, depth=depth, **stats(op)))
        inputs = children(op.children()) + children(op.subqueries())
        if kind in {"ReusedExchange", "ReusedSubquery"}:
            inputs.append(op.child())
        for child in inputs:
            edge = [visit(child, depth + 1), idx]
            if edge not in edges:
                edges.append(edge)
        return idx

    visit(root, 0)
    graph = {"nodes": nodes, "edges": edges}
    validate_graph(graph)
    return graph


def validate_graph(graph):
    import networkx as nx
    g = nx.DiGraph()
    g.add_nodes_from(range(len(graph["nodes"])))
    g.add_edges_from(graph["edges"])
    if (not graph["nodes"] or len(g) != len(graph["nodes"]) or not nx.is_directed_acyclic_graph(g)
            or [i for i in g if g.out_degree(i) == 0] != [0]):
        raise ValueError("Expected a directed graph with one consumer root at 0")
    for i, n in enumerate(graph["nodes"]):
        if any(v is not None and v < 0 for v in (n["bytes"], n["rows"])) or not n["op"]:
            raise ValueError("Malformed operator")
        n["depth"] = nx.shortest_path_length(g, i, 0)


def read_plan(m, name):
    path = directory(m["version"], name)
    meta = read(path / "meta.json")
    graph = read(path / "graph.json")
    if (key(graph) != meta["graph_id"] or digest(path / "physical.txt") != meta["raw_sha256"]
            or meta["reference"] != CFG["reference"] or meta["version"] != m["version"]
            or meta["spark"] != CFG["spark_version"] or meta["template"] != name or meta["job_ids"]):
        raise ValueError("Mismatched plan or action detected")
    return meta, graph


def capture(spark, manifest, name):
    import time
    sc = spark.sparkContext
    path = directory(manifest["version"], name)
    if (path / "meta.json").exists():
        return read_plan(manifest, name)[0]
    sc.setJobGroup(name, "pre-action plan extraction")
    before = time.monotonic()
    frame = add_tables(spark, manifest, name)
    execution = frame._jdf.queryExecution()
    physical = execution.executedPlan()
    raw = physical.toString()
    formatted = spark._sc._jvm.PythonSQLUtils.explainString(execution, "formatted")
    graph = extract(physical)
    ids = sc.statusTracker().getJobIdsForGroup(name)
    if ids:
        raise RuntimeError(f"Reference capture triggered Spark jobs {ids}")
    path.mkdir(parents=True, exist_ok=True)
    (path / "physical.txt").write_text(raw)
    (path / "formatted.txt").write_text(formatted)
    save(path / "graph.json", graph)
    meta = dict(template=name, graph_id=key(graph), raw_sha256=digest(path / "physical.txt"),
                reference=CFG["reference"], version=manifest["version"], spark=sc.version,
                job_ids=list(ids), elapsed_s=time.monotonic()-before, application=sc.applicationId,
                operators=len(graph["nodes"]), edges=len(graph["edges"]))
    save(path / "meta.json", meta, exclusive=True)
    return meta
