# Marks posts that aren't public in local previews. The deployed build runs
# without --unpublished and --drafts, so it never loads these posts.
Jekyll::Hooks.register :site, :post_read do |site|
  site.posts.docs.each do |post|
    next unless post.draft? || post.data["published"] == false

    post.data["title"] = "(UNPUBLISHED) #{post.data["title"]}"
  end
end
