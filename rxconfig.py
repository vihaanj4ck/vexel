import reflex as rx
import reflex_xy

config = rx.Config(
    app_name="vexel_app",
    plugins=[
        rx.plugins.SitemapPlugin(),
        rx.plugins.TailwindV4Plugin(),
        reflex_xy.XYPlugin(),
    ],
)
