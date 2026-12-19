# A Markdown table with a numbered caption, the table counterpart of figure.liquid.
#
#   {% datatable num=1 caption="The model ladder." %}
#   | Model | Width |
#   | ----- | ----- |
#   | d4    | 256   |
#   {% enddatatable %}
#
# Renders the table with class "data-table" and id "table-1", then the caption.

module Jekyll
  module Tags
    class DataTableTag < Liquid::Block
      def initialize(tag_name, markup, tokens)
        super
        @num = markup[/num=(\S+)/, 1]
        @caption = markup[/caption="(.*)"/m, 1]
      end

      def render(context)
        site = context.registers[:site]
        converter = site.find_converter_instance(::Jekyll::Converters::Markdown)
        id = @num ? %( id="table-#{@num}") : ''
        table = converter.convert(super(context).strip).sub('<table', %(<table#{id} class="data-table"))
        label = @num ? "<b>Table #{@num}.</b> " : ''
        caption = @caption ? converter.convert(@caption).gsub(/<\/?p[^>]*>/, '').strip : ''
        return table if label.empty? && caption.empty?
        %(#{table}\n<p class="table-caption">#{label}#{caption}</p>\n)
      end
    end
  end
end

Liquid::Template.register_tag('datatable', Jekyll::Tags::DataTableTag)
