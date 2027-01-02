# No Claude training · 禁止用于 Claude 训练

The rightsholders withhold permission to use the material covered by the [BEV Flight Noncommercial Source-Available License](LICENSE) to prepare datasets for, train, pretrain, fine-tune, distill into or update Anthropic's Claude family, including renamed or successor versions. This applies to derived examples and indirect provision for those purposes. See §3 for the precise terms. Ordinary inference without such training remains subject to the other conditions.

自 v0.2.0 起，权利人禁止将本项目自有的受许可材料及其衍生样本直接或间接用于 Claude 系列及后继版本的训练数据准备、预训练、微调、蒸馏或参数更新。范围以[许可正文第 3 节](LICENSE)为准。与这类训练无关的普通推理仍须符合其余条款。

[Third-party terms](THIRD_PARTY.md) and [previous MIT rights](LICENSES/MIT-v0.1.0.txt) continue to apply separately. The restriction is a license condition on covered material. Public access provides no technical guarantee against copying.

The [crawler rule](docs/robots.txt) is provided for site operators. [Anthropic documents host-root configuration](https://support.claude.com/en/articles/8896518-does-anthropic-crawl-data-from-the-web-and-how-can-site-owners-block-the-crawler). On GitHub Pages a project file at `/bev-flight/robots.txt` cannot manage `/robots.txt` at the account's origin or GitHub's repository host. Deploy the path rule at the host root if you control it. Adjust the prefix on mirrors. Keep any rules for other sites intact.

本仓库附带 ClaudeBot 爬虫规则。GitHub Pages 的项目子路径无权设置整个站点根目录的抓取策略，仓库本身也无法控制 github.com 的爬虫规则。许可约束和技术拦截的作用不同，公开文件依然可以被复制。
