from prometheus_fastapi_instrumentator import Instrumentator, metrics
from prometheus_client import Counter, Histogram

SUBSYSTEM = "model"
NAMESPACE = "text_summarization"

instrumentator = Instrumentator(
    should_group_status_codes=True,
    should_ignore_untemplated=True,
    should_instrument_requests_inprogress=True,
    should_respect_env_var=False,
    excluded_handlers=["/metrics"],
    inprogress_name="fastapi_inprogress",
    inprogress_labels=True,
)

# Existing HTTP metrics
instrumentator.add(
    metrics.latency(
        should_include_handler=True,
        should_include_method=True,
        should_include_status=True,
        metric_namespace=NAMESPACE,
        metric_subsystem=SUBSYSTEM
    )
).add(
    metrics.requests(
        should_include_handler=True,
        should_include_method=False,
        should_include_status=True,
        metric_namespace=NAMESPACE,
        metric_subsystem=SUBSYSTEM
    )
)

# Custom model request counter
MODEL_REQUESTS = Counter(
    name="inference_requests_total",
    documentation="Number of inference requests per model",
    labelnames=["model"],
    namespace=NAMESPACE,
    subsystem=SUBSYSTEM
)

# Custom model latency histogram
MODEL_LATENCY = Histogram(
    name="inference_duration_seconds",
    documentation="Inference duration per model",
    labelnames=["model"],
    namespace=NAMESPACE,
    subsystem=SUBSYSTEM,
    buckets=(
        0.01, 0.025, 0.05, 0.1, 0.25,
        0.5, 0.75, 1, 2.5, 5, 10, 30, 60
    )
)

for model in ["qwen", "t5-v1", "t5-v2"]:
    MODEL_REQUESTS.labels(model=model)
    MODEL_LATENCY.labels(model=model)