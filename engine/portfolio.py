from engine.orders import Fill, Position, Trade, Side
from engine.state import Bar

_QTY_EPS = 1e-12


def _unrealized(pos: Position, price: float) -> float:
    if pos.side == Side.BUY:
        return (price - pos.entry_price) * pos.qty
    return (pos.entry_price - price) * pos.qty


class Portfolio:
    def __init__(self, starting_capital: float):
        self.cash = starting_capital
        self.positions: list[Position] = []
        self.trades: list[Trade] = []
        self._next_pos_id = 1

    def apply_fill(self, fill: Fill, time: int | None = None) -> None:
        t = fill.time if time is None else time
        if not fill.reduce_only:
            self.cash -= fill.fee
            pos = Position(
                id=self._next_pos_id, side=fill.side, qty=fill.qty,
                entry_price=fill.price, entry_time=t, tag=fill.tag,
                fees_paid=fill.fee, orig_qty=fill.qty,
            )
            self._next_pos_id += 1
            self.positions.append(pos)
            return

        pos = self._find(fill.target_position_id)
        if pos is None:
            return                       # позиция не найдена -> ни fill, ни комиссии
        self.cash -= fill.fee
        close_qty = min(fill.qty, pos.qty)
        sign = 1.0 if pos.side == Side.BUY else -1.0
        pnl = (fill.price - pos.entry_price) * close_qty * sign
        self.cash += pnl
        pos.realized_pnl += pnl
        pos.fees_paid += fill.fee
        pos.qty -= close_qty
        pos.last_exit_price = fill.price
        pos.last_exit_time = t
        if pos.qty <= _QTY_EPS:
            self.trades.append(Trade(
                side=pos.side, qty=pos.orig_qty,
                entry_time=pos.entry_time, entry_price=pos.entry_price,
                exit_time=t, exit_price=fill.price,
                fees=pos.fees_paid, pnl=pos.realized_pnl,
                mae=pos.mae, mfe=pos.mfe,
                entry_tag=pos.tag, exit_tag=fill.tag,
            ))
            self.positions.remove(pos)

    def update_excursions(self, bar: Bar) -> None:
        for pos in self.positions:
            if pos.side == Side.BUY:
                pos.mfe = max(pos.mfe, (bar.high - pos.entry_price) * pos.qty)
                pos.mae = min(pos.mae, (bar.low - pos.entry_price) * pos.qty)
            else:
                pos.mfe = max(pos.mfe, (pos.entry_price - bar.low) * pos.qty)
                pos.mae = min(pos.mae, (pos.entry_price - bar.high) * pos.qty)

    def equity(self, price: float) -> float:
        return self.cash + sum(_unrealized(p, price) for p in self.positions)

    def _find(self, pos_id):
        for p in self.positions:
            if p.id == pos_id:
                return p
        return None
