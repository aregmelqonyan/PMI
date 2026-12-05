/**
 * Smoke tests: every page renders against recorded API responses (see backend/tests/ui_fixtures.py),
 * and the review screen's keyboard shortcuts call the right action. Nothing here talks to a server.
 */
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import aiStatus from "./fixtures/ai_status.json";
import document from "./fixtures/document.json";
import documents from "./fixtures/documents.json";
import evaluation from "./fixtures/evaluation.json";
import health from "./fixtures/health.json";
import meta from "./fixtures/meta.json";
import passages from "./fixtures/passages.json";
import playground from "./fixtures/playground.json";
import records from "./fixtures/records.json";
import split from "./fixtures/split.json";

const mockApi = vi.hoisted(() => ({
  health: vi.fn(),
  meta: vi.fn(),
  documents: vi.fn(),
  document: vi.fn(),
  records: vi.fn(),
  passages: vi.fn(),
  aiStatus: vi.fn(),
  gold: vi.fn(),
  evaluation: vi.fn(),
  split: vi.fn(),
  playground: vi.fn(),
  history: vi.fn(),
  decide: vi.fn(),
  undo: vi.fn(),
  edit: vi.fn(),
}));

vi.mock("../api", async () => {
  const actual = await vi.importActual<typeof import("../api")>("../api");
  return { ...actual, api: mockApi, connection: { subscribe: () => () => undefined } };
});

import App from "../App";

function renderAt(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <App />
    </MemoryRouter>,
  );
}

beforeEach(() => {
  Element.prototype.scrollIntoView = vi.fn();
  mockApi.health.mockResolvedValue(health);
  mockApi.meta.mockResolvedValue(meta);
  mockApi.documents.mockResolvedValue(documents);
  mockApi.document.mockResolvedValue(document);
  mockApi.records.mockImplementation((_id: string, method = "b0") => Promise.resolve(method === "b0" ? records : []));
  mockApi.passages.mockResolvedValue(passages);
  mockApi.aiStatus.mockResolvedValue(aiStatus);
  mockApi.gold.mockResolvedValue([]);
  mockApi.evaluation.mockResolvedValue(evaluation);
  mockApi.split.mockResolvedValue(split);
  mockApi.playground.mockResolvedValue(playground);
  mockApi.history.mockResolvedValue([]);
  mockApi.decide.mockImplementation((id: string, decision: string) =>
    Promise.resolve({ ...records.find((r) => r.id === id)!, review_status: decision }));
  mockApi.undo.mockImplementation((id: string) => Promise.resolve(records.find((r) => r.id === id)!));
});

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

describe("pages render", () => {
  it("Documents: list, accurate privacy wording, backup", async () => {
    renderAt("/documents");
    expect(await screen.findByText(document.filename)).toBeTruthy();
    expect(screen.getByText(/Processed on the EngiReq server you are connected to/)).toBeTruthy();
    expect(screen.queryByText(/Processed on this computer/)).toBeNull();
    expect(screen.getByText("Download backup")).toBeTruthy();
  });

  it("Documents: loading and error states", async () => {
    mockApi.documents.mockReturnValueOnce(new Promise(() => undefined));
    renderAt("/documents");
    expect(screen.getByText("Loading documents…")).toBeTruthy();
    cleanup();
    mockApi.documents.mockRejectedValueOnce(new Error("The EngiReq server is not reachable."));
    renderAt("/documents");
    expect(await screen.findByText("The document list could not be loaded")).toBeTruthy();
    expect(screen.getByText("Try again")).toBeTruthy();
  });

  it("Review screen: records, progress, filters and shortcut hint", async () => {
    renderAt(`/documents/${document.id}`);
    expect(await screen.findByRole("heading", { name: document.filename })).toBeTruthy();
    expect(screen.getByText(`0 of ${records.length} reviewed`)).toBeTruthy();
    expect(screen.getByLabelText("Keyboard shortcuts")).toBeTruthy();
    for (const name of ["To review", "Accepted", "Corrected", "Rejected"]) expect(screen.getByRole("button", { name: new RegExp(name) })).toBeTruthy();
    expect(screen.getByLabelText("Type")).toBeTruthy();
    expect(screen.getByLabelText("Flag")).toBeTruthy();
  });

  it("Review screen: there is no bulk or automatic accept", async () => {
    renderAt(`/documents/${document.id}`);
    await screen.findByRole("heading", { name: document.filename });
    const labels = screen.getAllByRole("button").map((b) => b.textContent ?? "");
    expect(labels.some((label) => /accept all|bulk|auto/i.test(label))).toBe(false);
  });

  it("Review screen: keyboard shortcuts act on the selected record only", async () => {
    renderAt(`/documents/${document.id}`);
    await screen.findByRole("heading", { name: document.filename });
    await waitFor(() => expect(screen.getAllByText(records[0].record.requirement_id).length).toBeGreaterThan(0));
    await act(async () => {
      fireEvent.keyDown(window, { key: "a" });
    });
    expect(mockApi.decide).toHaveBeenCalledTimes(1);
    expect(mockApi.decide.mock.calls[0][0]).toBe(records[0].id);
    expect(mockApi.decide.mock.calls[0][1]).toBe("accepted");
    await act(async () => {
      fireEvent.keyDown(window, { key: "u" });
    });
    expect(mockApi.undo).toHaveBeenCalledTimes(1);
    await act(async () => {
      fireEvent.keyDown(window, { key: "?" });
    });
    expect(screen.getByText(/there is no bulk or automatic accept/)).toBeTruthy();
  });

  it("Try a sentence renders", async () => {
    renderAt("/playground");
    expect(await screen.findByRole("heading", { level: 1 })).toBeTruthy();
  });

  it("Evaluation renders from stored labels only", async () => {
    renderAt("/evaluation");
    expect(await screen.findByRole("heading", { name: "Evaluation" })).toBeTruthy();
    expect(await screen.findByText(/No labeled passages in this view/)).toBeTruthy();
  });

  it("marks every page as demo data in demo mode", async () => {
    mockApi.health.mockResolvedValue({ ...health, demo: true });
    renderAt("/evaluation");
    expect(await screen.findByText(/Synthetic documents and labels generated for demonstration/)).toBeTruthy();
  });

  it("warns when the server's storage is temporary", async () => {
    mockApi.health.mockResolvedValue({ ...health, storage: "ephemeral" });
    renderAt("/documents");
    expect(await screen.findByText(/Storage on this server is temporary/)).toBeTruthy();
  });
});
