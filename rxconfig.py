import reflex as rx
import reflex_xy

config = rx.Config(
    app_name="build_memora_context_management_system",
    plugins=[
        rx.plugins.SitemapPlugin(),
        rx.plugins.TailwindV4Plugin(),
        reflex_xy.XYPlugin(),
    ],
)
