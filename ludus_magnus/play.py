"""Serve a local browser chessboard against a trained Ludus Magnus checkpoint."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socketserver
import threading

import chess
import torch

from ludus_magnus.model import ChessTransformer
from ludus_magnus.legality import select_legal_move
from ludus_magnus.tokenizer import BOS, VOCAB, encode

ROOT = Path(__file__).resolve().parents[1]


class LocalServer(ThreadingHTTPServer):
    def server_bind(self):
        # Avoid an unnecessary reverse-DNS lookup during local-only startup.
        socketserver.TCPServer.server_bind(self)
        self.server_name = "localhost"
        self.server_port = self.socket.getsockname()[1]


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(checkpoint["vocab"]) != VOCAB:
        raise ValueError("Checkpoint vocabulary does not match this tokenizer")
    model = ChessTransformer(**checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def board_from_moves(moves):
    if not isinstance(moves, list) or len(moves) > 511:
        raise ValueError("Invalid or too-long move history")
    board = chess.Board()
    for move in moves:
        if not isinstance(move, str):
            raise ValueError("Moves must be strings")
        board.push_uci(move)
    return board


def describe(board):
    replay = board.root()
    san = []
    for move in board.move_stack:
        san.append(replay.san(move))
        replay.push(move)
    return {
        "board": {chess.square_name(sq): piece.symbol()
                  for sq, piece in board.piece_map().items()},
        "legal_moves": [move.uci() for move in board.legal_moves],
        "turn": "white" if board.turn else "black",
        "game_over": board.is_game_over(),
        "result": board.result(),
        "check": board.is_check(),
        "san": san,
    }


@torch.inference_mode()
def predict(model, moves, board, legal_filter=True):
    if board.is_game_over():
        raise ValueError("The game is already over")
    ids = [BOS, *encode(moves)]
    if len(ids) > model.max_length:
        raise ValueError("This game exceeds the model's context limit")
    logits = model(torch.tensor([ids], dtype=torch.long))[0, -1]
    probabilities = torch.softmax(logits, dim=-1)
    indices = torch.argsort(logits, descending=True, stable=True)[:5]
    values = probabilities[indices]
    legal = {move.uci() for move in board.legal_moves}
    raw = [
        {"move": VOCAB[i], "probability": float(p),
         "legal": VOCAB[i] in legal}
        for p, i in zip(values.tolist(), indices.tolist())
    ]
    selected = raw[0]["move"]
    if legal_filter:
        move = select_legal_move(logits, board)
        if move is None:
            raise ValueError("No legal move available")
        selected = move.uci()
    return {
        "move": selected, "legal": selected in legal, "raw": raw,
        "raw_move": raw[0]["move"], "raw_legal": raw[0]["legal"],
        "filtered": legal_filter and not raw[0]["legal"],
    }


def handler_for(model, legal_filter=True):
    inference_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, status, content_type, data):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/":
                self.send_error(404)
                return
            self.send_bytes(200, "text/html; charset=utf-8", (ROOT / "web" / "board.html").read_bytes())

        def do_POST(self):
            if self.path not in ("/api/board", "/api/predict"):
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 65536:
                    raise ValueError("Invalid request size")
                data = json.loads(self.rfile.read(length))
                moves = data["moves"]
                board = board_from_moves(moves)
                response = describe(board)
                response["legal_filter"] = legal_filter
                if self.path == "/api/predict":
                    with inference_lock:
                        response.update(predict(model, moves, board, legal_filter))
                self.send_bytes(200, "application/json", json.dumps(response).encode())
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
                self.send_bytes(400, "application/json", json.dumps({"error": str(error)}).encode())

    return Handler


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "checkpoints" / "king_safety_comparison_v1" / "king_safety" / "epoch-2.pt")
    parser.add_argument("--port", type=int, default=8765)
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--legal-filter", action="store_true", dest="legal_filter",
                        help="play the highest-scoring legal move (default)")
    policy.add_argument("--raw", action="store_false", dest="legal_filter",
                        help="diagnostics only: allow illegal raw predictions, which stop the game")
    parser.set_defaults(legal_filter=True)
    return parser


def main():
    args = argument_parser().parse_args()
    model = load_model(args.checkpoint)
    server = LocalServer(("127.0.0.1", args.port), handler_for(model, args.legal_filter))
    print(f"Play at http://127.0.0.1:{args.port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
