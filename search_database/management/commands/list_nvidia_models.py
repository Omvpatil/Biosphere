from django.core.management.base import BaseCommand
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from search_database.utils.llm_factory import get_nvidia_connection


class Command(BaseCommand):
    help = (
        "List chat models available on the configured NVIDIA NIM endpoint. "
        "Put the chosen ID in NVIDIA_MODEL and set AI_PROVIDER=nvidia."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "filter", nargs="?", default="", help="Only show IDs containing this text (e.g. 'llama')"
        )

    def handle(self, *args, **options):
        needle = options["filter"].lower()
        models = ChatNVIDIA.get_available_models(**get_nvidia_connection())
        rows = sorted(
            (m.id, m.model_type or "-") for m in models if needle in m.id.lower()
        )
        for model_id, model_type in rows:
            self.stdout.write(f"{model_id:<60} {model_type}")
        self.stdout.write(self.style.SUCCESS(f"{len(rows)} model(s)"))
