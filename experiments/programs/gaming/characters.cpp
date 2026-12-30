#include "characters.h"

#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace {

// The texts are made of these. What they say does not matter for the speed.
constexpr const char *kTexts[] = {
    "You are a tavern keeper in a fantasy village. A traveller asks about the road north. Reply in character.",
    "You are a blacksmith. Explain to an apprentice why the forge temperature matters. Reply in character.",
    "You are a city guard at the gate. Someone without papers wants to enter. Reply in character.",
    "You are a merchant haggling over the price of silk. Reply in character.",
    "You are a scholar in a ruined library describing what you have found. Reply in character.",
    "You are a ship's navigator explaining the coming storm to the crew. Reply in character.",
    "You are a healer describing a patient's condition to their family. Reply in character.",
    "You are a farmer complaining about the harvest to a neighbour. Reply in character.",
};

[[noreturn]] void give_up(const std::string &why) {
    std::fprintf(stderr, "llama.cpp: %s\n", why.c_str());
    std::exit(1);
}

std::vector<llama_token> text_with(const llama_vocab *vocabulary, int tokens) {
    std::string text;
    for (size_t i = 0; text.size() < static_cast<size_t>(tokens) * 8; i++) text += kTexts[i % std::size(kTexts)];
    std::vector<llama_token> result(text.size());
    const int length = llama_tokenize(vocabulary, text.c_str(), static_cast<int32_t>(text.size()), result.data(),
                                      static_cast<int32_t>(result.size()), true, true);
    if (length < tokens) give_up("the text is too short");
    result.resize(static_cast<size_t>(tokens));
    return result;
}

} // namespace

Characters::Characters(const std::string &model, int count, int tokens, int at_once) {
    std::future<void> ready = ready_.get_future();
    thread_                 = std::thread([=, this] { read(model, count, tokens, at_once); });
    ready.wait();
}

Characters::~Characters() {
    stop_ = true;
    thread_.join();
}

double Characters::seconds_per_text(Clock::time_point start, Clock::time_point end) const {
    std::lock_guard lock(mutex_);
    const auto      first = std::ranges::lower_bound(finished_, start);
    const auto      after = std::ranges::upper_bound(finished_, end);
    if (after - first < 2) return 0;
    const std::chrono::duration<double> seconds = after[-1] - first[0];
    return seconds.count() / static_cast<double>(after - first - 1);
}

void Characters::read(const std::string &file, int count, int tokens, int at_once) {
    llama_log_set([](ggml_log_level level, const char *text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);
    llama_backend_init();

    llama_model_params for_model = llama_model_default_params();
    for_model.n_gpu_layers       = 99; // all of them
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(file.c_str(), for_model), llama_model_free);
    if (!model) give_up("cannot load " + file);

    const int            room        = tokens + 8; // for each character
    const int            part        = at_once > 0 ? at_once : room;
    llama_context_params for_context = llama_context_default_params();
    for_context.n_ctx                = static_cast<uint32_t>(room * count);
    for_context.n_batch              = static_cast<uint32_t>(part);
    for_context.n_ubatch             = static_cast<uint32_t>(part);
    for_context.n_seq_max            = static_cast<uint32_t>(count);
    for_context.n_threads            = 4;
    for_context.n_threads_batch      = 4;
    for_context.kv_unified           = false; // The characters have nothing in common.
    for_context.flash_attn           = true;
    const std::unique_ptr<llama_context, decltype(&llama_free)> context(
        llama_init_from_model(model.get(), for_context), llama_free);
    if (!context) give_up("cannot create a context");

    const std::vector<llama_token> text  = text_with(llama_model_get_vocab(model.get()), tokens);
    llama_batch                    batch = llama_batch_init(std::max(tokens, 512), 0, count);

    const auto let_read = [&](int character) {
        llama_memory_seq_rm(llama_get_memory(context.get()), character, -1, -1); // It forgets the last text.
        for (int first = 0; first < tokens; first += part) {
            batch.n_tokens = std::min(part, tokens - first);
            for (int i = 0; i < batch.n_tokens; i++) {
                batch.token[i]     = text[static_cast<size_t>(first + i)];
                batch.pos[i]       = first + i;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = character;
                batch.logits[i]    = first + i + 1 == tokens; // Only the answer to the whole text counts.
            }
            if (llama_decode(context.get(), batch) != 0) give_up("cannot read a text");
            tokens_read_ += static_cast<size_t>(batch.n_tokens);
        }
        std::lock_guard lock(mutex_);
        finished_.push_back(Clock::now());
    };
    let_read(0);
    ready_.set_value();
    for (int character = 0; !stop_; character = (character + 1) % count) let_read(character);
    llama_batch_free(batch);
}
