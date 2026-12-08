#include "dgl/models/image_upscale.h"

#include <algorithm>

#include "core/ggml_extend_backend.h"
#include "core/util.h"
#include "model/upscaler/daclip.hpp"
#include "model/upscaler/esrgan.hpp"
#include "model/upscaler/mosr.hpp"
#include "model/upscaler/scale.hpp"
#include "model/upscaler/nafnet.hpp"
#include "model/upscaler/xrestormer.hpp"
#include "model_manager.h"
#include "runtime/tiling.h"

namespace sd::dgl::models {
    namespace {
        constexpr int kRestorerMinTile = 512;
    }

    ImageUpscaleModel::ImageUpscaleModel(const std::shared_ptr<ModelManager::ResourceHandle>& manager)
        : manager_(manager) {}

    ImageUpscaleModel::~ImageUpscaleModel() {
        if (auto* value = runner()) {
            value->runner_end();
        }
        if (auto manager = manager_.lock()) {
            GGML_ASSERT(manager->unregister_param_tensors(weights_));
            if (source_file_ != 0) {
                GGML_ASSERT(manager->unregister_model_source(source_file_));
            }
        }
    }

    GGMLRunner* ImageUpscaleModel::runner() const {
        if (xrestormer_ != nullptr) {
            return xrestormer_.get();
        }
        if (nafnet_ != nullptr) {
            return nafnet_.get();
        }
        if (daclip_ != nullptr) {
            return daclip_.get();
        }
        return mosr_ != nullptr ? static_cast<GGMLRunner*>(mosr_.get()) : esrgan_.get();
    }

    int ImageUpscaleModel::scale() const {
        if (xrestormer_ != nullptr) {
            return xrestormer_->config.scale;
        }
        if (nafnet_ != nullptr || daclip_ != nullptr) {
            return 1;
        }
        if (mosr_ != nullptr) {
            return mosr_->config.scale;
        }
        return esrgan_ != nullptr ? esrgan_->config.scale : 1;
    }

    std::unique_ptr<ImageUpscaleModel> build_image_upscale_model(
        const std::shared_ptr<ModelManager::ResourceHandle>& manager,
        SDBackendManager& backends,
        ModelLoader loader,
        const std::string& path,
        bool conv_direct,
        ggml_type weight_type) {
        if (manager == nullptr) {
            return nullptr;
        }
        const auto backend        = backends.runtime_backend(SDBackendModule::UPSCALER);
        const auto params_backend = backends.params_backend(SDBackendModule::UPSCALER);
        if (backend == nullptr || params_backend == nullptr) {
            LOG_ERROR("failed to initialize upscaler backends");
            return nullptr;
        }
        auto model          = std::unique_ptr<ImageUpscaleModel>(new ImageUpscaleModel(manager));
        model->source_file_ = manager->register_model_source(std::move(loader));
        if (model->source_file_ == 0) {
            return nullptr;
        }
        const auto& tensors    = manager->model_source(model->source_file_).get_tensor_storage_map();
        const auto description = sd::upscaling::describe(tensors);
        if (description.architecture == sd::upscaling::Architecture::Unknown) {
            LOG_ERROR("unsupported image upscaler weights: '%s'", path.c_str());
            return nullptr;
        }
        std::map<std::string, ggml_tensor*> weights;
        if (description.architecture == sd::upscaling::Architecture::XRestormer) {
            model->xrestormer_ = std::make_unique<XRestormer>(backend, tensors, manager);
            if (model->xrestormer_->net == nullptr) {
                LOG_ERROR("unsupported X-Restormer weights: '%s'", path.c_str());
                return nullptr;
            }
            model->xrestormer_->get_param_tensors(weights);
        } else if (description.architecture == sd::upscaling::Architecture::DaCLIP) {
            model->daclip_ = std::make_unique<DaCLIPUIR>(backend, tensors, manager);
            if (!model->daclip_->valid()) {
                LOG_ERROR("unsupported DA-CLIP weights: '%s'", path.c_str());
                return nullptr;
            }
            model->daclip_->get_param_tensors(weights);
        } else if (description.architecture == sd::upscaling::Architecture::NAFNet) {
            model->nafnet_ = std::make_unique<NAFNet>(backend, tensors, manager);
            if (model->nafnet_->net == nullptr) {
                LOG_ERROR("unsupported NAFNet weights: '%s'", path.c_str());
                return nullptr;
            }
            model->nafnet_->get_param_tensors(weights);
        } else if (description.architecture == sd::upscaling::Architecture::MoSR) {
            model->mosr_ = std::make_unique<MoSR>(backend, tensors, manager);
            if (model->mosr_->mosr_net == nullptr) {
                LOG_ERROR("unsupported MoSR weights: '%s'", path.c_str());
                return nullptr;
            }
            model->mosr_->get_param_tensors(weights);
        } else {
            model->esrgan_ = std::make_unique<ESRGAN>(backend, tensors, manager);
            if (model->esrgan_->rrdb_net == nullptr) {
                LOG_ERROR("unsupported ESRGAN weights: '%s'", path.c_str());
                return nullptr;
            }
            model->esrgan_->get_param_tensors(weights);
        }
        for (const auto& entry : weights) {
            model->weights_.push_back(entry.second);
        }
        const auto mode = backends.params_backend_is_disk(SDBackendModule::UPSCALER)
                              ? ModelManager::ResidencyMode::Disk
                              : ModelManager::ResidencyMode::ParamBackend;
        if (!manager->register_param_tensors(ModelComponent::Upscaler, std::move(weights), mode,
                                             backend, params_backend, nullptr, false, false, nullptr,
                                             model->source_file_, VERSION_ESRGAN) ||
            !manager->validate_param_tensors(model->weights_)) {
            LOG_ERROR("register upscaler weights failed: '%s'", path.c_str());
            return nullptr;
        }
        // DA-CLIP runs its U-Net 100 times per tile; direct convolution is about twice as
        // fast as im2col there.
        model->runner()->set_conv2d_direct_enabled(conv_direct || model->daclip_ != nullptr);
        LOG_INFO("Upscaler architecture: %s, weight type: %s", model->runner()->get_desc().c_str(), ggml_type_name(weight_type));
        return model;
    }

    Tensor<float> upscale_image_tensor(ImageUpscaleModel& model, const Tensor<float>& input, int n_threads, int tile_size) {
        if (input.empty() || input.dim() != 4 || (input.shape()[2] != 3 && input.shape()[2] != 4)) {
            LOG_ERROR("upscaler expects a 4D RGB or RGBA image tensor");
            return {};
        }
        struct RunnerEnd {
            GGMLRunner* runner;
            ~RunnerEnd() { runner->runner_end(); }
        } cleanup{model.runner()};
        const bool has_alpha = input.shape()[2] == 4;
        auto rgb             = has_alpha ? sd::ops::slice(input, 2, 0, 3) : input;
        const auto compute   = [&](const Tensor<float>& tensor) {
            if (model.xrestormer_ != nullptr) {
                return model.xrestormer_->compute(n_threads, tensor);
            }
            if (model.nafnet_ != nullptr) {
                return model.nafnet_->compute(n_threads, tensor);
            }
            if (model.daclip_ != nullptr) {
                return model.daclip_->compute(n_threads, tensor);
            }
            return model.mosr_ != nullptr ? model.mosr_->compute(n_threads, tensor) : model.esrgan_->compute(n_threads, tensor);
        };
        const int scale = model.scale();
        // X-Restormer's channel attention and NAFNet's channel pooling see the whole
        // tile; small tiles shift their statistics and leave visible seams. The minimum
        // counts network pixels, so the SR model (which runs at the output size) gets
        // a proportionally smaller input tile.
        if (model.daclip_ != nullptr) {
            // DA-CLIP reads the degradation type from a 224x224 view of the whole image,
            // once, before tiling.
            if (!model.daclip_->encode(n_threads, rgb)) {
                LOG_ERROR("DA-CLIP encode failed");
                return {};
            }
        }
        const int min_tile = (model.xrestormer_ != nullptr || model.nafnet_ != nullptr || model.daclip_ != nullptr) ? std::max(1, kRestorerMinTile / scale) : 0;
        if (tile_size > 0 && tile_size < min_tile) {
            LOG_INFO("%s: raising tile size from %d to %d", model.runner()->get_desc().c_str(), tile_size, min_tile);
            tile_size = min_tile;
        }
        Tensor<float> output;
        if (tile_size <= 0 || (input.shape()[0] <= tile_size && input.shape()[1] <= tile_size)) {
            output = compute(rgb);
        } else {
            output = process_tiles_2d(rgb,
                                      static_cast<int>(input.shape()[0] * scale),
                                      static_cast<int>(input.shape()[1] * scale),
                                      scale, tile_size, tile_size, 0.25f, false, false, compute);
        }
        if (output.empty()) {
            LOG_ERROR("upscaler compute failed");
            return {};
        }
        if (has_alpha) {
            auto alpha = sd::ops::slice(input, 2, 3, 4);
            auto shape = alpha.shape();
            shape[0]   = output.shape()[0];
            shape[1]   = output.shape()[1];
            alpha      = sd::ops::interpolate(alpha, shape, sd::ops::InterpolateMode::Bilinear);
            output     = sd::ops::concat(output, alpha, 2);
        }
        return output;
    }
}
