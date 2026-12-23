// Python bindings: python -c "import _flowmaker"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <string>
#include <vector>

#include "flowmaker/buckets.hpp"
#include "flowmaker/data.hpp"
#include "flowmaker/sim.hpp"

namespace py = pybind11;

template <class T>
static py::array_t<T> to_np(const std::vector<T>& v) {
    py::array_t<T> a(static_cast<py::ssize_t>(v.size()));
    if (!v.empty()) std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(T));
    return a;
}

static py::dict stats_dict(const fm::ConvertStats& s) {
    py::dict d;
    d["rows"] = s.rows; d["header_rows"] = s.header_rows; d["bad_rows"] = s.bad_rows;
    d["off_tick"] = s.off_tick; d["out_of_day"] = s.out_of_day; d["time_clamped"] = s.time_clamped;
    d["first_t"] = s.first_t; d["last_t"] = s.last_t;
    return d;
}

static py::dict result_dict(const fm::SimResult& r) {
    const size_t n = r.fills.size();
    std::vector<int32_t> t(n), side(n), px(n);
    std::vector<float> qty(n);
    std::vector<double> mid(n), m1(n), m5(n), m30(n);
    for (size_t i = 0; i < n; ++i) {
        const fm::Fill& f = r.fills[i];
        t[i] = f.t; side[i] = f.side; px[i] = f.px; qty[i] = f.qty;
        mid[i] = f.mid; m1[i] = f.mid_1s; m5[i] = f.mid_5s; m30[i] = f.mid_30s;
    }
    py::dict d;
    d["t"] = to_np(t); d["side"] = to_np(side); d["px"] = to_np(px); d["qty"] = to_np(qty);
    d["mid"] = to_np(mid); d["mid_1s"] = to_np(m1); d["mid_5s"] = to_np(m5); d["mid_30s"] = to_np(m30);
    d["n_orders"] = r.n_orders; d["n_cancels"] = r.n_cancels; d["n_rejects"] = r.n_rejects;
    d["quoted_ms_bid"] = r.quoted_ms_bid; d["quoted_ms_ask"] = r.quoted_ms_ask;
    d["cash_ticks"] = r.cash_ticks; d["inventory"] = r.inventory; d["final_mid"] = r.final_mid;
    d["events"] = r.events;
    return d;
}

PYBIND11_MODULE(_flowmaker, m) {
    m.doc() = "flowmaker C++ core: Binance CSV conversion, bucketing and a queue-aware market-making simulator";

    py::class_<fm::SimConfig>(m, "SimConfig")
        .def(py::init<>())
        .def_readwrite("strategy", &fm::SimConfig::strategy)
        .def_readwrite("latency_ms", &fm::SimConfig::latency_ms)
        .def_readwrite("lot", &fm::SimConfig::lot)
        .def_readwrite("max_inv_lots", &fm::SimConfig::max_inv_lots)
        .def_readwrite("inv_skew_lots", &fm::SimConfig::inv_skew_lots)
        .def_readwrite("theta_ticks", &fm::SimConfig::theta_ticks)
        .def_readwrite("cancel_model", &fm::SimConfig::cancel_model)
        .def_readwrite("start_ms", &fm::SimConfig::start_ms)
        .def_readwrite("end_ms", &fm::SimConfig::end_ms)
        .def_readwrite("signal_bucket_ms", &fm::SimConfig::signal_bucket_ms);

    m.attr("SYMMETRIC") = static_cast<int>(fm::SYMMETRIC);
    m.attr("INVENTORY") = static_cast<int>(fm::INVENTORY);
    m.attr("SIGNAL") = static_cast<int>(fm::SIGNAL);
    m.attr("SIGNAL_INVENTORY") = static_cast<int>(fm::SIGNAL_INVENTORY);
    m.attr("PESSIMISTIC") = static_cast<int>(fm::PESSIMISTIC);
    m.attr("PROPORTIONAL") = static_cast<int>(fm::PROPORTIONAL);
    m.attr("OPTIMISTIC") = static_cast<int>(fm::OPTIMISTIC);

    m.def("convert_quotes", [](const std::string& src, const std::string& dst, int64_t tick_e8, int64_t day_ms) {
        fm::ConvertStats s;
        { py::gil_scoped_release nogil; s = fm::convert_quotes(src, dst, tick_e8, day_ms); }
        return stats_dict(s);
    }, py::arg("src"), py::arg("dst"), py::arg("tick_e8"), py::arg("day_start_ms"));

    m.def("convert_trades", [](const std::string& src, const std::string& dst, int64_t tick_e8, int64_t day_ms) {
        fm::ConvertStats s;
        { py::gil_scoped_release nogil; s = fm::convert_trades(src, dst, tick_e8, day_ms); }
        return stats_dict(s);
    }, py::arg("src"), py::arg("dst"), py::arg("tick_e8"), py::arg("day_start_ms"));

    m.def("bucketize", [](const std::string& qpath, const std::string& tpath, int32_t bucket_ms) {
        fm::Mapped<fm::Quote> q(qpath);
        fm::Mapped<fm::Trade> t(tpath);
        fm::Buckets b;
        { py::gil_scoped_release nogil; b = fm::bucketize(q.data(), q.size(), t.data(), t.size(), bucket_ms); }
        py::dict d;
        d["bid"] = to_np(b.bid); d["ask"] = to_np(b.ask); d["bq"] = to_np(b.bq); d["aq"] = to_np(b.aq);
        d["has_state"] = to_np(b.has_state); d["ofi"] = to_np(b.ofi);
        d["buy_vol"] = to_np(b.buy_vol); d["sell_vol"] = to_np(b.sell_vol);
        d["n_trades"] = to_np(b.n_trades); d["n_quotes"] = to_np(b.n_quotes);
        d["n_quote_rows"] = static_cast<int64_t>(q.size()); d["n_trade_rows"] = static_cast<int64_t>(t.size());
        return d;
    }, py::arg("quotes_bin"), py::arg("trades_bin"), py::arg("bucket_ms") = 1000);

    m.def("simulate", [](const std::string& qpath, const std::string& tpath, const std::vector<fm::SimConfig>& cfgs,
                         py::object signal) {
        fm::Mapped<fm::Quote> q(qpath);
        fm::Mapped<fm::Trade> t(tpath);
        std::vector<double> sig;
        if (!signal.is_none()) {
            auto a = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(signal);
            if (!a) throw std::runtime_error("signal must be a float array");
            sig.assign(a.data(), a.data() + a.size());
        }
        py::list out;
        for (const auto& c : cfgs) {
            fm::SimResult r;
            {
                py::gil_scoped_release nogil;
                r = fm::simulate(q.data(), q.size(), t.data(), t.size(), c, sig.empty() ? nullptr : sig.data(), sig.size());
            }
            out.append(result_dict(r));
        }
        return out;
    }, py::arg("quotes_bin"), py::arg("trades_bin"), py::arg("configs"), py::arg("signal") = py::none());
}
