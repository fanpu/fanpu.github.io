# Orders _data/artifacts.yml for display, so the templates can list it as is.
#
# - newest date first
# - entries with the same date keep the order they have in the file
# - entries that share a `series` sit together, ordered by `part`, at the
#   place of the newest part of that series
module Jekyll
  class ArtifactOrder < Generator
    safe true
    priority :high

    def generate(site)
      items = site.data["artifacts"]
      return unless items.is_a?(Array)

      site.data["artifacts"] = self.class.order(items)
    end

    def self.order(items)
      indexed = items.each_with_index.map { |item, i| [item, i] }
      blocks = indexed.group_by { |item, i| item["series"] || "__single_#{i}" }.values
      blocks = blocks.map do |block|
        {
          date: block.map { |item, _| item["date"].to_s }.max,
          index: block.map { |_, i| i }.min,
          items: block.sort_by { |item, i| [item["part"] || 0, i] }.map(&:first),
        }
      end
      blocks.sort_by! { |b| [b[:date], -b[:index]] }
      blocks.reverse.flat_map { |b| b[:items] }
    end
  end
end
