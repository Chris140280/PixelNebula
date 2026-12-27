"""
Batch Module
Batch-Warteschlange für mehrere Stacking-Jobs

Copyright (C) 2025  CHFDev - Christian Franke
Lizenz: GNU General Public License v3.0
Siehe LICENSE Datei für Details.
"""

import os
import threading
import time
from pathlib import Path
from typing import List, Optional, Callable, Dict, Any
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import queue

from .project import Project


class JobStatus(Enum):
    """Status eines Batch-Jobs"""
    PENDING = "Wartend"
    RUNNING = "Läuft"
    COMPLETED = "Abgeschlossen"
    FAILED = "Fehlgeschlagen"
    CANCELLED = "Abgebrochen"


@dataclass
class BatchJob:
    """Ein einzelner Stacking-Job in der Warteschlange"""
    id: str = ""
    name: str = ""
    project: Optional[Project] = None
    output_path: str = ""
    status: JobStatus = JobStatus.PENDING
    progress: float = 0.0
    status_message: str = ""
    created: str = ""
    started: str = ""
    finished: str = ""
    error_message: str = ""

    def __post_init__(self):
        if not self.id:
            self.id = f"job_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{id(self) % 10000}"
        if not self.created:
            self.created = datetime.now().isoformat()
        if not self.name and self.project:
            self.name = self.project.name

    def to_dict(self) -> dict:
        return {
            'id': self.id,
            'name': self.name,
            'output_path': self.output_path,
            'status': self.status.value,
            'progress': self.progress,
            'status_message': self.status_message,
            'created': self.created,
            'started': self.started,
            'finished': self.finished,
            'error_message': self.error_message,
        }


class BatchQueue:
    """
    Warteschlange für Batch-Verarbeitung von Stacking-Jobs
    """

    def __init__(self):
        self.jobs: List[BatchJob] = []
        self.current_job: Optional[BatchJob] = None
        self._queue = queue.Queue()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._cancel_current = False

        # Callbacks
        self.on_job_started: Optional[Callable[[BatchJob], None]] = None
        self.on_job_progress: Optional[Callable[[BatchJob, float, str], None]] = None
        self.on_job_completed: Optional[Callable[[BatchJob], None]] = None
        self.on_queue_completed: Optional[Callable[[], None]] = None

        # Processor Factory (wird vom Hauptprogramm gesetzt)
        self.processor_factory: Optional[Callable[[], Any]] = None

    def add_job(self,
                project: Project,
                output_path: str,
                name: str = "") -> BatchJob:
        """
        Fügt einen Job zur Warteschlange hinzu

        Args:
            project: Das auszuführende Projekt
            output_path: Ausgabepfad für das Ergebnis
            name: Optional Job-Name

        Returns:
            Der erstellte BatchJob
        """
        job = BatchJob(
            project=project,
            output_path=output_path,
            name=name or project.name,
        )
        self.jobs.append(job)
        self._queue.put(job)
        return job

    def add_project_file(self,
                         project_path: str,
                         output_path: str) -> Optional[BatchJob]:
        """
        Fügt einen Job aus einer Projektdatei hinzu

        Args:
            project_path: Pfad zur .pnb Datei
            output_path: Ausgabepfad

        Returns:
            BatchJob oder None bei Fehler
        """
        from .project import ProjectManager

        project = ProjectManager.load_project(project_path)
        if project is None:
            return None

        return self.add_job(project, output_path)

    def remove_job(self, job_id: str) -> bool:
        """Entfernt einen wartenden Job"""
        for i, job in enumerate(self.jobs):
            if job.id == job_id and job.status == JobStatus.PENDING:
                self.jobs.pop(i)
                # Aus Queue entfernen ist aufwendig, markiere stattdessen
                job.status = JobStatus.CANCELLED
                return True
        return False

    def clear_pending(self):
        """Entfernt alle wartenden Jobs"""
        for job in self.jobs:
            if job.status == JobStatus.PENDING:
                job.status = JobStatus.CANCELLED

        # Queue neu aufbauen
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

        for job in self.jobs:
            if job.status == JobStatus.PENDING:
                self._queue.put(job)

    def start(self):
        """Startet die Batch-Verarbeitung"""
        if self._running:
            return

        self._running = True
        self._cancel_current = False
        self._thread = threading.Thread(target=self._process_queue, daemon=True)
        self._thread.start()

    def stop(self):
        """Stoppt die Batch-Verarbeitung nach dem aktuellen Job"""
        self._running = False

    def cancel_current(self):
        """Bricht den aktuellen Job ab"""
        self._cancel_current = True

    def _process_queue(self):
        """Verarbeitet die Warteschlange (läuft im Thread)"""
        while self._running:
            try:
                job = self._queue.get(timeout=1.0)
            except queue.Empty:
                continue

            if job.status == JobStatus.CANCELLED:
                continue

            if not self._running:
                break

            self._process_job(job)

        # Queue abgeschlossen
        if self.on_queue_completed:
            self.on_queue_completed()

    def _process_job(self, job: BatchJob):
        """Verarbeitet einen einzelnen Job"""
        self.current_job = job
        job.status = JobStatus.RUNNING
        job.started = datetime.now().isoformat()
        job.progress = 0.0
        job.status_message = "Starte..."

        if self.on_job_started:
            self.on_job_started(job)

        try:
            if self.processor_factory is None:
                raise RuntimeError("Keine Processor Factory gesetzt")

            processor = self.processor_factory()

            # Progress Callback einrichten
            def progress_cb(current: int, total: int, message: str):
                job.progress = (current / total * 100) if total > 0 else 0
                job.status_message = message
                if self.on_job_progress:
                    self.on_job_progress(job, job.progress, message)

            def status_cb(message: str):
                job.status_message = message

            processor.set_progress_callback(progress_cb)
            processor.set_status_callback(status_cb)

            # Projekt-Einstellungen anwenden und verarbeiten
            settings = job.project.settings

            success = processor.process_project(
                project=job.project,
                output_path=job.output_path,
                cancel_check=lambda: self._cancel_current,
            )

            if self._cancel_current:
                job.status = JobStatus.CANCELLED
                job.status_message = "Abgebrochen"
                self._cancel_current = False
            elif success:
                job.status = JobStatus.COMPLETED
                job.progress = 100.0
                job.status_message = "Abgeschlossen"
            else:
                job.status = JobStatus.FAILED
                job.status_message = "Fehlgeschlagen"
                job.error_message = "Verarbeitung fehlgeschlagen"

        except Exception as e:
            job.status = JobStatus.FAILED
            job.status_message = "Fehler"
            job.error_message = str(e)

        job.finished = datetime.now().isoformat()
        self.current_job = None

        if self.on_job_completed:
            self.on_job_completed(job)

    def get_status(self) -> dict:
        """Gibt den aktuellen Status zurück"""
        pending = sum(1 for j in self.jobs if j.status == JobStatus.PENDING)
        running = sum(1 for j in self.jobs if j.status == JobStatus.RUNNING)
        completed = sum(1 for j in self.jobs if j.status == JobStatus.COMPLETED)
        failed = sum(1 for j in self.jobs if j.status == JobStatus.FAILED)

        return {
            'total': len(self.jobs),
            'pending': pending,
            'running': running,
            'completed': completed,
            'failed': failed,
            'is_running': self._running,
            'current_job': self.current_job.to_dict() if self.current_job else None,
        }

    def get_jobs_summary(self) -> List[dict]:
        """Gibt Übersicht aller Jobs zurück"""
        return [job.to_dict() for job in self.jobs]
