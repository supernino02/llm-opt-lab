"""Reuse the ZO inference controllers with shared analysis worker extensions."""
from src.pipelines.zeroth_order.runtime.inference import InferenceEngine, LoRaInferenceEngine


class AnalysisEngineOptions:
    extension = "src.pipelines.zeroth_order.analysis.worker.AnalysisWorker"

    def __init__(self, *args, trust_remote_code=False, **kwargs):
        self.trust_remote_code = trust_remote_code
        super().__init__(*args, **kwargs)

    def _get_engine_kwargs(self):
        return super()._get_engine_kwargs() | {
            "worker_extension_cls": self.extension,
            "trust_remote_code": self.trust_remote_code,
        }


class AnalysisEngine(AnalysisEngineOptions, InferenceEngine):
    pass


class AnalysisLoRaEngine(AnalysisEngineOptions, LoRaInferenceEngine):
    extension = "src.pipelines.zeroth_order.analysis.worker.AnalysisLoRaWorker"
