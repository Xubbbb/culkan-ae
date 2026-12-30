// The characters of the game. A language model reads what they are told, with llama.cpp as it is.
#pragma once

#include <atomic>
#include <chrono>
#include <future>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class Characters {
public:
    using Clock = std::chrono::steady_clock;

    // Loads the model. From then on, a thread lets the model read one text after another, for one character after
    // another, as fast as the GPU allows. Each text has the same number of tokens. The model gets this many of them at
    // once, or the whole text if this is 0.
    //
    // This is the first use of CUDA in the program, so Vulkan's device has to exist already.
    Characters(const std::string &model, int count, int tokens, int at_once);
    ~Characters();

    // How many tokens has the model read so far?
    size_t tokens_read() const { return tokens_read_; }

    // How many seconds did it need for a text, on average? This looks at the texts that it began and finished
    // between two moments. It is 0 if there are none.
    double seconds_per_text(Clock::time_point start, Clock::time_point end) const;

private:
    void read(const std::string &model, int count, int tokens, int at_once);

    std::promise<void>  ready_;
    std::atomic<bool>   stop_        = false;
    std::atomic<size_t> tokens_read_ = 0;
    std::thread         thread_;

    mutable std::mutex             mutex_;    // protects what follows
    std::vector<Clock::time_point> finished_; // when it finished each text, and so began with the next one
};
