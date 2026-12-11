"""Soundstage in the CPU Workshop: the page in a frame, for preparing projects without a GPU.

Projects live in the shared workspace database, so a project written and cast here opens on
the GPU endpoint, where it is spoken.
"""
from functools import partial

from ..media_console import add_workshop_routes, workshop_column
from .bindings import SoundstageActions
from .handlers import SoundstageHandlers, SoundstageServices
from .tab import build_soundstage_tab


def build_soundstage_workshop(tab, ui, runtime, store, *, images=None):
    from h3_app.drama3.serving.takes import takes_root

    from .page import install_soundstage_page
    from .project_visuals import planning_export
    from ..api_images import interrupt_api_image

    export = planning_export(runtime)
    if images is not None:
        from h3_app.hosted_image import API_IMAGE_ENGINES

        from .visuals import video_export
        from ..image.page import Live
        export = video_export(images.controller, images.deps)
        export.engines = [(label, engine_id) for label, engine_id in export.engines if engine_id in API_IMAGE_ENGINES]
        export.settings = Live(images.pages.job_options)

    handlers = SoundstageHandlers(SoundstageServices(lambda: runtime, None, None, None))
    actions = SoundstageActions.of(handlers, interrupt=None)
    build_soundstage_tab(workshop_column(tab), actions, gpu=False)
    add_workshop_routes(ui, partial(
        install_soundstage_page, actions=actions, store=store, output_dir=runtime.output_dir,
        takes_dir=lambda: takes_root(runtime), runtime_config=lambda: runtime, gpu=False,
        interrupt=interrupt_api_image, video_export=export))
    return actions
