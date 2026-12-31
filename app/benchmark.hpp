#pragma once
#include "common.hpp"
#include <fftw3.h>
#include <memory>

namespace app {
struct FFTW {
    Index n;
    using Buffer = std::unique_ptr<fftw_complex, decltype(&fftw_free)>;
    Buffer in, out;
    fftw_plan plan{};
    double setup;
    FFTW(const Vec& x, unsigned flags, Index side)
        : n(x.size()), in(fftw_alloc_complex(n), fftw_free), out(fftw_alloc_complex(n), fftw_free) {
        if (!in || !out)
            throw std::bad_alloc();
        auto t = Clock::now();
        plan =
            side ? fftw_plan_dft_2d(int(side), int(side), in.get(), out.get(), FFTW_FORWARD, flags)
                 : fftw_plan_dft_1d(int(n), in.get(), out.get(), FFTW_FORWARD, flags);
        setup = ns(t);
        need(plan, "FFTW plan failed");
        for (Index j = 0; j < n; j++) {
            in.get()[j][0] = x[j].real();
            in.get()[j][1] = x[j].imag();
        }
    }
    FFTW(const FFTW&) = delete;
    ~FFTW() {
        if (plan)
            fftw_destroy_plan(plan);
    }
    void execute() const {
        fftw_execute(plan);
    }
    Vec result() const {
        Vec y(n);
        for (Index i = 0; i < n; i++)
            y[i] = C(out.get()[i][0], out.get()[i][1]);
        return y;
    }
};
struct Times {
    double median, minimum;
    Index batch;
};
template <class F> double sample(Index batch, const F& fn) {
    auto t = Clock::now();
    for (Index j = 0; j < batch; j++)
        fn();
    return ns(t) / double(batch);
}
template <class F> Index calibrate(Index ms, const F& fn) {
    fn();
    Index batch = 1;
    for (;;) {
        double elapsed = sample(batch, fn) * batch;
        if (elapsed >= ms * 1.e6 || batch >= (Index(1) << 22))
            return batch;
        batch *= std::clamp(Index((ms * 1.e6) / std::max(1., elapsed)), Index(2), Index(16));
    }
}
}
