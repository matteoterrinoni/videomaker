"""CLI interface — the main entry point."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from videomaker.config import AIProvider, AIProviderConfig, AppSettings, ProjectConfig

app = typer.Typer(
    name="videomaker",
    help="AI-powered video editing pipeline → DaVinci Resolve project",
    no_args_is_help=True,
)
console = Console()


def _build_settings(
    ai_provider: str | None = None,
    ai_key: str | None = None,
    ai_model: str | None = None,
) -> AppSettings:
    settings = AppSettings()
    if ai_provider:
        settings.ai = AIProviderConfig(
            provider=AIProvider(ai_provider),
            api_key=ai_key or "",
            model=ai_model or "",
        )
    return settings


@app.command()
def init(
    project_dir: Path = typer.Argument(..., help="Project directory"),
    footage: Path = typer.Option(..., "--footage", "-f", help="Path to footage directory"),
    reference: Optional[Path] = typer.Option(None, "--reference", "-r", help="Reference video"),
    audio: list[Path] = typer.Option([], "--audio", "-a", help="Audio track(s)"),
    name: Optional[str] = typer.Option(None, "--name", "-n", help="Project name"),
):
    """Initialize a new videomaker project."""
    project_dir = project_dir.resolve()
    project_dir.mkdir(parents=True, exist_ok=True)

    project_name = name or project_dir.name

    config = ProjectConfig(
        name=project_name,
        footage_dir=footage.resolve(),
        reference_video=reference.resolve() if reference else None,
        audio_tracks=[a.resolve() for a in audio],
    )
    config.save(project_dir)

    console.print(f"✓ Project '{project_name}' initialized at {project_dir}")
    console.print(f"  Footage: {footage}")
    if reference:
        console.print(f"  Reference: {reference}")
    for a in audio:
        console.print(f"  Audio: {a}")
    console.print(f"\nNext: [bold]videomaker run {project_dir}[/bold]")


@app.command()
def run(
    project_dir: Path = typer.Argument(..., help="Project directory"),
    ai_provider: Optional[str] = typer.Option(None, "--ai-provider", "-p",
        help="AI provider: claude, openai, gemini, none"),
    ai_key: Optional[str] = typer.Option(None, "--ai-key", "-k",
        help="API key for AI provider"),
    ai_model: Optional[str] = typer.Option(None, "--ai-model",
        help="Override AI model name"),
    output: Optional[str] = typer.Option(None, "--output", "-o",
        help="Output project name"),
    duration: Optional[float] = typer.Option(None, "--duration", "-d",
        help="Override target duration in seconds (default: from reference)"),
    skip_enrich: bool = typer.Option(False, "--skip-enrich",
        help="Skip AI enrichment phase"),
    interactive: bool = typer.Option(False, "--interactive", "-i",
        help="Enter interactive editing session after building timeline"),
):
    """Run the full pipeline: ingest → analyze → build timeline → export."""
    from videomaker.pipeline import Pipeline

    settings = _build_settings(ai_provider, ai_key, ai_model)
    pipeline = Pipeline(project_dir.resolve(), settings)

    try:
        pipeline.ingest()
        pipeline.compute_embeddings()
        if not skip_enrich:
            pipeline.enrich()
        pipeline.analyze_reference()
        pipeline.analyze_audio_tracks()
        pipeline.select_music(duration)
        pipeline.build_timeline(duration)

        if interactive:
            _run_interactive(pipeline)
        else:
            pipeline.export(output_name=output)
    finally:
        pipeline.close()


@app.command()
def edit(
    project_dir: Path = typer.Argument(..., help="Project directory"),
    ai_provider: Optional[str] = typer.Option(None, "--ai-provider", "-p",
        help="AI provider: claude, openai, gemini"),
    ai_key: Optional[str] = typer.Option(None, "--ai-key", "-k",
        help="API key for AI provider"),
    ai_model: Optional[str] = typer.Option(None, "--ai-model",
        help="Override AI model name"),
):
    """Open an interactive editing session on an existing project.

    Loads the project's footage database, reference analysis, and audio.
    Then enters a chat session where you can refine the timeline with
    natural language commands.

    Requires that 'run' or 'ingest' has been executed first.
    """
    from videomaker.pipeline import Pipeline

    settings = _build_settings(ai_provider, ai_key, ai_model)
    pipeline = Pipeline(project_dir.resolve(), settings)

    try:
        # Load existing data (no re-ingest)
        console.print("Loading project data...")
        pipeline._ensure_embedder()
        pipeline._ensure_search_engine()
        pipeline.analyze_reference()
        pipeline.analyze_audio_tracks()
        pipeline.select_music()
        pipeline.build_timeline()

        _run_interactive(pipeline)
    finally:
        pipeline.close()


def _run_interactive(pipeline) -> None:
    """Run the interactive chat REPL."""
    session = pipeline.start_interactive_session()

    console.print()
    console.print(Panel(
        "[bold]Interactive Editing Session[/bold]\n\n"
        "Talk in natural language to modify the timeline.\n"
        "Examples:\n"
        '  "aggiungi una clip degli sposi che tagliano la torta dopo il ballo"\n'
        '  "al minuto 1:30 metti una sequenza rapida di gente che balla"\n'
        '  "sostituisci la clip a 0:45 con qualcosa di più romantico"\n'
        '  "show" — mostra la timeline corrente\n'
        '  "export" — esporta il progetto\n'
        '  "quit" — esci\n',
        title="videomaker",
        border_style="blue",
    ))

    while True:
        try:
            user_input = console.input("\n[bold blue]> [/bold blue]").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "q"):
            break

        if user_input.lower() == "export":
            pipeline.export()
            continue

        if user_input.lower() in ("show", "status", "timeline"):
            console.print(session.state.timeline.to_summary())
            continue

        # Send to AI-powered session
        with console.status("Thinking..."):
            response = asyncio.run(session.handle_message(user_input))

        console.print(f"\n{response}")

    console.print("\nSession ended.")


@app.command()
def ingest(
    project_dir: Path = typer.Argument(..., help="Project directory"),
):
    """Run only the ingest phase (proxies + scene detection)."""
    from videomaker.pipeline import Pipeline

    pipeline = Pipeline(project_dir.resolve())
    try:
        count = pipeline.ingest()
        console.print(f"\n✓ Ingested {count} clips")
    finally:
        pipeline.close()


@app.command()
def enrich(
    project_dir: Path = typer.Argument(..., help="Project directory"),
    ai_provider: str = typer.Option(..., "--ai-provider", "-p",
        help="AI provider: claude, openai, gemini"),
    ai_key: str = typer.Option(..., "--ai-key", "-k",
        help="API key for AI provider"),
    ai_model: Optional[str] = typer.Option(None, "--ai-model",
        help="Override AI model name"),
):
    """Run AI enrichment on ingested clips."""
    from videomaker.pipeline import Pipeline

    settings = _build_settings(ai_provider, ai_key, ai_model)
    pipeline = Pipeline(project_dir.resolve(), settings)
    try:
        count = pipeline.enrich()
        console.print(f"\n✓ Enriched {count} clips")
    finally:
        pipeline.close()


@app.command()
def stats(
    project_dir: Path = typer.Argument(..., help="Project directory"),
):
    """Show project statistics."""
    from videomaker.db import ClipDatabase

    project = ProjectConfig.load(project_dir.resolve())
    project.resolve_paths(project_dir.resolve())

    db = ClipDatabase(project.db_path)
    clips = db.get_all_clips()
    enriched = [c for c in clips if c.description]
    with_embedding = [c for c in clips if c.has_embedding]

    table = Table(title=f"Project: {project.name}")
    table.add_column("Metric", style="bold")
    table.add_column("Value")

    table.add_row("Total clips", str(len(clips)))
    table.add_row("With embeddings", str(len(with_embedding)))
    table.add_row("AI-enriched", str(len(enriched)))
    table.add_row("Total duration",
        f"{sum(c.duration for c in clips):.1f}s "
        f"({sum(c.duration for c in clips) / 3600:.1f}h)")
    table.add_row("Source files", str(len({c.source_file for c in clips})))
    table.add_row("Audio tracks", str(len(project.audio_tracks)))

    console.print(table)
    db.close()


@app.command()
def search(
    project_dir: Path = typer.Argument(..., help="Project directory"),
    query: str = typer.Argument(..., help="Natural language search query"),
    count: int = typer.Option(5, "--count", "-n", help="Number of results"),
    ai_provider: Optional[str] = typer.Option(None, "--ai-provider", "-p"),
    ai_key: Optional[str] = typer.Option(None, "--ai-key", "-k"),
):
    """Search clips with natural language."""
    from videomaker.analysis.embeddings import CLIPEmbedder
    from videomaker.db import ClipDatabase
    from videomaker.search.clip_search import ClipSearchEngine, SearchQuery
    from videomaker.search.vector_store import VectorStore

    settings = AppSettings()
    project = ProjectConfig.load(project_dir.resolve())
    project.resolve_paths(project_dir.resolve())

    db = ClipDatabase(project.db_path)
    embedder = CLIPEmbedder(settings.clip_model, settings.clip_pretrained)
    vs = VectorStore(project.vector_dir, embedding_dim=embedder.embedding_dim)
    engine = ClipSearchEngine(db, vs, embedder)

    search_query = SearchQuery(text_query=query, count=count)

    if ai_provider and ai_key:
        ai_config = AIProviderConfig(
            provider=AIProvider(ai_provider), api_key=ai_key
        )
        from videomaker.ai import create_ai_client
        client = create_ai_client(ai_config)
        if client:
            all_clips = db.get_all_clips()
            all_tags = set()
            for c in all_clips:
                all_tags.update(t.strip() for t in c.tags.split(",") if t.strip())

            params = asyncio.run(client.query_to_search(query, list(all_tags)))
            search_query = SearchQuery(
                text_query=params.get("text_query", query),
                tags=params.get("tags", []),
                subjects=params.get("subjects", ""),
                action=params.get("action", ""),
                emotion=params.get("emotion", ""),
                location=params.get("location", ""),
                min_energy=params.get("min_energy"),
                max_energy=params.get("max_energy"),
                count=params.get("count", count),
            )

    results = engine.search(search_query)

    table = Table(title=f"Search: '{query}'")
    table.add_column("#", width=3)
    table.add_column("Score", width=6)
    table.add_column("Source")
    table.add_column("Time")
    table.add_column("Description")

    for i, r in enumerate(results, 1):
        table.add_row(
            str(i),
            f"{r.combined_score:.2f}",
            Path(r.clip.source_file).name,
            f"{r.clip.start_time:.1f}-{r.clip.end_time:.1f}s",
            r.clip.description[:60] or "(no AI description)",
        )

    console.print(table)
    db.close()


if __name__ == "__main__":
    app()
