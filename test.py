# import logging
# import torch
# from os import path as osp
#
# from basicsr.data import build_dataloader, build_dataset
# from basicsr.models import build_model
# from basicsr.utils import get_env_info, get_root_logger, get_time_str, make_exp_dirs
# from basicsr.utils.options import dict2str, parse_options
#
#
# def test_pipeline(root_path):
#     # parse options, set distributed setting, set ramdom seed
#     opt, _ = parse_options(root_path, is_train=False)
#
#     torch.backends.cudnn.benchmark = True
#     # torch.backends.cudnn.deterministic = True
#
#     # mkdir and initialize loggers
#     make_exp_dirs(opt)
#     log_file = osp.join(opt['path']['log'], f"test_{opt['name']}_{get_time_str()}.log")
#     logger = get_root_logger(logger_name='basicsr', log_level=logging.INFO, log_file=log_file)
#     logger.info(get_env_info())
#     logger.info(dict2str(opt))
#
#     # create test dataset and dataloader
#     test_loaders = []
#     for _, dataset_opt in sorted(opt['datasets'].items()):
#         test_set = build_dataset(dataset_opt)
#         test_loader = build_dataloader(
#             test_set, dataset_opt, num_gpu=opt['num_gpu'], dist=opt['dist'], sampler=None, seed=opt['manual_seed'])
#         logger.info(f"Number of test images in {dataset_opt['name']}: {len(test_set)}")
#         test_loaders.append(test_loader)
#
#     # create model
#     model = build_model(opt)
#
#     for test_loader in test_loaders:
#         test_set_name = test_loader.dataset.opt['name']
#         logger.info(f'Testing {test_set_name}...')
#         model.validation(test_loader, current_iter=opt['name'], tb_logger=None, save_img=opt['val']['save_img'])
#
#
# if __name__ == '__main__':
#     root_path = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir))
#     test_pipeline(root_path)


import logging
import torch
from os import path as osp

from basicsr.data import build_dataloader, build_dataset
from basicsr.models import build_model
from basicsr.utils import get_env_info, get_root_logger, get_time_str, make_exp_dirs
from basicsr.utils.options import dict2str, parse_options


def test_pipeline(root_path):
    # parse options, set distributed setting, set ramdom seed
    opt, _ = parse_options(root_path, is_train=False)

    torch.backends.cudnn.benchmark = True
    # torch.backends.cudnn.deterministic = True

    # mkdir and initialize loggers
    make_exp_dirs(opt)
    log_file = osp.join(opt['path']['log'], f"test_{opt['name']}_{get_time_str()}.log")
    logger = get_root_logger(logger_name='basicsr', log_level=logging.INFO, log_file=log_file)
    logger.info(get_env_info())
    logger.info(dict2str(opt))

    # create test dataset and dataloader
    test_loaders = []
    for _, dataset_opt in sorted(opt['datasets'].items()):
        test_set = build_dataset(dataset_opt)
        test_loader = build_dataloader(
            test_set, dataset_opt, num_gpu=opt['num_gpu'], dist=opt['dist'], sampler=None, seed=opt['manual_seed'])
        logger.info(f"Number of test images in {dataset_opt['name']}: {len(test_set)}")
        test_loaders.append(test_loader)

    # create model
    model = build_model(opt)

    # ==============================================================================
    # 🌟🌟🌟 新增：部署态极限优化外挂 🌟🌟🌟
    # 此时 basicsr 已经加载好了预训练权重，正准备开始测试。
    # ==============================================================================
    # 1. 在 basicsr 框架中，实际的 PyTorch 网络结构通常被包裹在 model.net_g 中
    net = model.net_g if hasattr(model, 'net_g') else model

    # 2. 关闭梯度（推理必备）
    net.requires_grad_(False)
    device = next(net.parameters()).device  # 获取当前模型所在的设备

    # 3. Flex 编译 Bug 终极克星：1D 降维魔法
    # 如果你的测试配置文件 (*.yml) 里使用了 Flex，这段代码会拯救它
    for m in net.modules():
        if hasattr(m, 'attn_type') and m.attn_type == 'Flex':
            clean_table_1d = m.relative_position_bias.data.to(device).contiguous().view(-1)
            w_size = m.window_size[0]
            seq_len = (2 * w_size - 1) * (2 * w_size - 1)

            def make_1d_rpe_closure(table_1d, win_s, s_len):
                def bias_mod(score, b, h, q_idx, kv_idx):
                    q_h = q_idx // win_s
                    q_w = q_idx % win_s
                    k_h = kv_idx // win_s
                    k_w = kv_idx % win_s
                    rel_h = k_h - q_h + win_s - 1
                    rel_w = k_w - q_w + win_s - 1
                    rel_idx = rel_h * (2 * win_s - 1) + rel_w

                    flat_idx = h * s_len + rel_idx
                    return score + table_1d[flat_idx]

                return bias_mod

            m.get_rpe = make_1d_rpe_closure(clean_table_1d, w_size, seq_len)

    # 4. 执行重参数化融合！把大核的多分支和 Channel Shuffle 的权重彻底吸入！
    if hasattr(net, 'switch_to_deploy'):
        logger.info(">>> 正在执行结构重参数化融合 (switch_to_deploy)...")
        net.switch_to_deploy()
        logger.info(">>> 融合完成！多分支和 Channel Shuffle 已移除！")
    # ==============================================================================
    # 🌟🌟🌟 新增结束 🌟🌟🌟
    # ==============================================================================

    for test_loader in test_loaders:
        test_set_name = test_loader.dataset.opt['name']
        logger.info(f'Testing {test_set_name}...')

        # 注意：如果使用了 Flex，第一次跑 validation 里的第一张图时，
        # Triton 可能会在后台 JIT 编译十几秒，后面就会起飞了。
        model.validation(test_loader, current_iter=opt['name'], tb_logger=None, save_img=opt['val']['save_img'])


if __name__ == '__main__':
    # 为了防止 dynamo 报错，可以在最开头加上这两行屏蔽配置
    import torch._dynamo

    torch._dynamo.config.suppress_errors = True
    torch._dynamo.config.automatic_dynamic_shapes = False

    root_path = osp.abspath(osp.join(__file__, osp.pardir, osp.pardir))
    test_pipeline(root_path)
