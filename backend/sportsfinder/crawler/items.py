from enum import Enum

from scrapy import Field, Item


class Sport(str, Enum):
    FOOTBALL = "Football"


class ArticleItem(Item):
    id = Field()
    title = Field()
    description = Field()
    content = Field()
    date = Field()
    source = Field()
    url = Field()
    category = Field()
